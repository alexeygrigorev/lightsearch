"""
LSH (Locality-Sensitive Hashing) search strategy.

Uses random projections for approximate nearest neighbor search.
"""

import sqlite3

import numpy as np

from sqlitesearch.connection import _MAX_SQL_VARS, bulk_insert
from sqlitesearch.serde import dumps_json, dumps_ndarray, loads_json, loads_ndarray


class LSHStrategy:
    """LSH search strategy using random projections."""

    def __init__(
        self,
        n_tables: int = 8,
        hash_size: int = 16,
        n_probe: int = 2,
        seed: int | None = None,
    ):
        self.n_tables = n_tables
        self.hash_size = hash_size
        self.n_probe = n_probe
        self._seed = seed

        self._dimension: int | None = None
        self._random_vectors: np.ndarray | None = None  # (n_tables, hash_size, dim)
        self._random_vectors_flat: np.ndarray | None = None  # (n_tables*hash_size, dim)

    def init_tables(self, cursor: sqlite3.Cursor) -> None:
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS lsh_buckets (
                table_id INTEGER NOT NULL,
                hash_key TEXT NOT NULL,
                doc_id INTEGER NOT NULL,
                PRIMARY KEY (table_id, hash_key, doc_id)
            )
        """)
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_lsh_lookup "
            "ON lsh_buckets (table_id, hash_key)"
        )

    def save_params(self, cursor: sqlite3.Cursor) -> None:
        # Persist the projection matrix as raw float32 bytes plus the
        # n_tables/hash_size it was built with, so a reopen can restore the
        # exact shape without depending on the constructor args (issues #26,
        # #28) -- reopening with different n_tables/hash_size adopts the
        # persisted values instead of mis-reshaping and silently returning [].
        cursor.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            ("random_vectors", dumps_ndarray(self._random_vectors)),
        )
        cursor.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            ("lsh_n_tables", dumps_json(self.n_tables)),
        )
        cursor.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            ("lsh_hash_size", dumps_json(self.hash_size)),
        )

    def load_params(self, cursor: sqlite3.Cursor) -> bool:
        cursor.execute("SELECT value FROM metadata WHERE key = 'random_vectors'")
        row = cursor.fetchone()
        if row:
            self._random_vectors = loads_ndarray(row["value"])
            # Adopt the persisted hyperparameters (issue #28): the projections
            # were built with these, not whatever the constructor passed.
            cursor.execute("SELECT value FROM metadata WHERE key = 'lsh_n_tables'")
            nt = cursor.fetchone()
            if nt:
                self.n_tables = loads_json(nt["value"])
            cursor.execute("SELECT value FROM metadata WHERE key = 'lsh_hash_size'")
            hs = cursor.fetchone()
            if hs:
                self.hash_size = loads_json(hs["value"])
            self._dimension = self._random_vectors.shape[2]
            self._random_vectors_flat = self._random_vectors.reshape(
                self.n_tables * self.hash_size, self._dimension
            )
            return True
        return False

    def set_dimension(self, dimension: int) -> None:
        """Initialize random projections for the given dimension."""
        self._dimension = dimension
        self._generate_random_vectors(dimension)

    def build_index(self, cursor: sqlite3.Cursor, vectors: np.ndarray, doc_ids: list[int]) -> None:
        self._insert_lsh_buckets(cursor, vectors, doc_ids)

    def add_to_index(
        self,
        cursor: sqlite3.Cursor,
        vectors: np.ndarray,
        doc_ids: list[int],
        *,
        existing_ids: set[int] | None = None,
    ) -> None:
        # Re-adding a vector for an existing id used to raise IntegrityError on
        # the (table_id, hash_key, doc_id) primary key, or leave stale buckets
        # for a changed vector (issue #21). Drop the old buckets first.
        if existing_ids:
            self._delete_buckets(cursor, existing_ids)
        self._insert_lsh_buckets(cursor, vectors, doc_ids)

    def _delete_buckets(self, cursor: sqlite3.Cursor, doc_ids) -> None:
        max_vars = getattr(self, "_max_vars", _MAX_SQL_VARS)
        ids = list(doc_ids)
        for i in range(0, len(ids), max_vars):
            chunk = ids[i : i + max_vars]
            ph = ",".join(["?"] * len(chunk))
            cursor.execute(f"DELETE FROM lsh_buckets WHERE doc_id IN ({ph})", chunk)

    def _insert_lsh_buckets(
        self, cursor: sqlite3.Cursor, vectors: np.ndarray, doc_ids: list[int]
    ) -> None:
        """Hash ``vectors`` and bulk-insert their (table_id, hash_key, doc_id) rows.

        Split out from build_index so the int8-cache LSH variants can insert just
        the new buckets during add() without rebuilding their quantized cache.
        """
        all_signs = self._hash_vectors_batch(vectors)
        lsh_rows = []
        for i, doc_id in enumerate(doc_ids):
            for table_id in range(self.n_tables):
                hash_key = self._signs_to_hash_str(all_signs[i, table_id])
                lsh_rows.append((table_id, hash_key, doc_id))
        bulk_insert(
            cursor, "lsh_buckets", ["table_id", "hash_key", "doc_id"], lsh_rows,
            max_vars=getattr(self, "_max_vars", _MAX_SQL_VARS),
        )

    def find_candidates(
        self,
        cursor: sqlite3.Cursor,
        query_vector: np.ndarray,
        *,
        override: dict[str, int] | None = None,
        filter_ids: set[int] | None = None,  # noqa: ARG002 — LSH has no graph to skip within
    ) -> set[int]:
        n_probe = override["n_probe"] if override and "n_probe" in override else self.n_probe
        hash_keys = self._hash_vector_all_tables(query_vector)

        hit_counts: dict[int, int] = {}
        for table_id, exact_key in enumerate(hash_keys):
            probe_keys = self._generate_probe_keys(exact_key, n_probe)
            placeholders = ",".join("?" * len(probe_keys))
            cursor.execute(
                f"SELECT doc_id FROM lsh_buckets "
                f"WHERE table_id = ? AND hash_key IN ({placeholders})",
                [table_id] + probe_keys,
            )
            for row in cursor.fetchall():
                hit_counts[row["doc_id"]] = hit_counts.get(row["doc_id"], 0) + 1

        if len(hit_counts) <= 50000:
            return set(hit_counts.keys())

        sorted_candidates = sorted(hit_counts.items(), key=lambda x: x[1], reverse=True)
        return {doc_id for doc_id, _ in sorted_candidates[:50000]}

    def clear_index(self, cursor: sqlite3.Cursor) -> None:
        cursor.execute("DELETE FROM lsh_buckets")
        self._dimension = None
        self._random_vectors = None
        self._random_vectors_flat = None

    # --- Internal LSH methods ---

    def _generate_random_vectors(self, dimension: int) -> None:
        rng = np.random.default_rng(self._seed)
        self._random_vectors = rng.standard_normal(
            size=(self.n_tables, self.hash_size, dimension)
        ).astype(np.float32)
        self._random_vectors_flat = self._random_vectors.reshape(
            self.n_tables * self.hash_size, dimension
        )

    def _hash_vector_all_tables(self, vector: np.ndarray) -> list[str]:
        projections = self._random_vectors_flat @ vector
        projections = projections.reshape(self.n_tables, self.hash_size)
        signs = (projections > 0).astype(np.uint8)
        return ["".join(str(b) for b in row) for row in signs]

    def _hash_vectors_batch(self, vectors: np.ndarray) -> np.ndarray:
        projections = self._random_vectors_flat @ vectors.T
        projections = projections.reshape(self.n_tables, self.hash_size, len(vectors))
        return (projections > 0).transpose(2, 0, 1)

    @staticmethod
    def _signs_to_hash_str(signs_row: np.ndarray) -> str:
        return "".join(str(int(b)) for b in signs_row)

    @staticmethod
    def _generate_probe_keys(exact_hash: str, n_probe: int) -> list[str]:
        keys = [exact_hash]
        if n_probe <= 0:
            return keys
        n = len(exact_hash)
        chars = list(exact_hash)
        flip = {"0": "1", "1": "0"}
        for i in range(n):
            flipped = chars.copy()
            flipped[i] = flip[flipped[i]]
            keys.append("".join(flipped))
        if n_probe >= 2:
            for i in range(n):
                for j in range(i + 1, n):
                    flipped = chars.copy()
                    flipped[i] = flip[flipped[i]]
                    flipped[j] = flip[flipped[j]]
                    keys.append("".join(flipped))
        return keys
