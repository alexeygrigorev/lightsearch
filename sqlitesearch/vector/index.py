"""
VectorSearchIndex - Persistent vector search with pluggable strategies.

Supports HNSW, LSH, LSH_INT8, and IVF modes for approximate nearest neighbor
search, followed by exact cosine similarity reranking.
"""

import json
import sqlite3
import threading
from datetime import date, datetime
from typing import Any

import numpy as np

from sqlitesearch.connection import (
    bulk_insert_returning_ids,
    bulk_upsert,
    connect,
    fetch_ids_by_key,
    is_remote_url,
    max_sql_vars,
    normalize_id_value,
)
from sqlitesearch.serde import META_FORMAT_VERSION, dumps_json, loads_json
from sqlitesearch.operators import OPERATORS, is_range_filter
from sqlitesearch.vector.base import VectorMode
from sqlitesearch.vector.strategy_lsh import LSHStrategy

# When a filter matches at most this many vectors, skip the ANN index and run
# an exact cosine rerank over the filtered subset (cheap: vectors are cached in
# memory). Beyond it, fall back to the ANN path with adaptive over-fetch.
# Cardinality-aware filtering mirrors what Qdrant/Milvus/pgvector do: exact scan
# for selective filters, filtered ANN otherwise.
_DEFAULT_EXACT_FILTER_THRESHOLD = 20_000
_DEFAULT_HNSW_BROAD_FILTER_RATIO = 0.5


class VectorSearchIndex:
    """
    A persistent vector search index with pluggable search strategies.

    Supports mode="hnsw" (default), mode="lsh", mode="lsh_int8", and mode="ivf".

    API:
    - __init__(mode="hnsw", keyword_fields=None, numeric_fields=None, date_fields=None, id_field=None, db_path=..., **kwargs)
    - fit(vectors, payload) - Index vectors (only if index is empty)
    - add(vector, doc) - Add a single vector with document
    - search(query_vector, filter_dict=None, num_results=10, output_ids=False)
    """

    def __init__(
        self,
        mode: str = "hnsw",
        keyword_fields: list[str] | None = None,
        numeric_fields: list[str] | None = None,
        date_fields: list[str] | None = None,
        id_field: str | None = None,
        db_path: str = "sqlitesearch_vectors.db",
        backend: str = "sqlite3",
        auth_token: str | None = None,
        replica_path: str | None = None,
        # LSH params (kept as explicit kwargs for backward compatibility)
        n_tables: int = 8,
        hash_size: int = 16,
        n_probe: int = 2,
        seed: int | None = None,
        # IVF params
        n_clusters: int | None = None,
        n_probe_clusters: int = 4,
        # HNSW params
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        # HNSW only: serve nav vectors from a disk-backed memmap and drop the
        # index's float32 cache, trading a little search latency for flat
        # steady-state RSS as the corpus grows. Ignored for other modes.
        disk_backed: bool = False,
        # Filtered search: max filtered-subset size for the exact-scan branch.
        # None -> _DEFAULT_EXACT_FILTER_THRESHOLD. Set 0 to always use the ANN
        # path for filtered queries.
        exact_filter_threshold: int | None = None,
    ):
        self.keyword_fields = list(keyword_fields) if keyword_fields is not None else []
        self.numeric_fields = list(numeric_fields) if numeric_fields is not None else []
        self.date_fields = list(date_fields) if date_fields is not None else []
        self.id_field = id_field
        self.db_path = db_path
        # A remote URL as db_path means a Turso embedded replica (set up in
        # connect()). Treat it as the libsql backend here so bulk inserts use
        # the network-sized batches.
        if is_remote_url(db_path) and backend == "sqlite3":
            backend = "libsql"
        self.backend = backend
        self.auth_token = auth_token
        self.replica_path = replica_path
        self._max_vars = max_sql_vars(backend)
        self._local = threading.local()
        # Every connection this index opens (across threads), so close() can
        # release worker-thread connections too (issue #29). Connections are
        # thread-local, but this registry is shared and guarded by the lock.
        self._all_conns: set[Any] = set()
        self._conn_lock = threading.Lock()
        # Serialises writes + in-memory cache mutation across threads of one
        # process (issue #22). Cross-process writers are caught by the HNSW
        # generation guard; this covers the thread-local-connection + shared
        # strategy/cache race within a single VectorSearchIndex.
        self._write_lock = threading.RLock()

        # Expose LSH params as attributes for backward compatibility with tests
        self.n_tables = n_tables
        self.hash_size = hash_size
        self.n_probe = n_probe

        # In-memory vector cache for fast reranking
        self._dimension: int | None = None
        self._cached_vectors: np.ndarray | None = None
        self._cached_vector_norms: np.ndarray | None = None
        self._cached_doc_ids: list[int] | None = None
        self._cached_docs: list[dict] | None = None
        self._id_to_cache_idx: dict[int, int] | None = None
        self._filter_cache: dict[tuple, dict[str, Any]] = {}
        self._filter_cache_max_entries = 16

        # Add id_field to keyword_fields if provided and not already there. Skip
        # the built-in "id" rowid column: it's already the PK, so adding a TEXT
        # column named "id" would clash with it ("duplicate column name").
        if self.id_field and self.id_field != "id" and self.id_field not in self.keyword_fields:
            self.keyword_fields.append(self.id_field)

        # Create strategy
        mode_enum = VectorMode(mode)
        self._mode = mode_enum
        self._exact_filter_threshold = exact_filter_threshold
        if mode_enum == VectorMode.LSH:
            self._strategy = LSHStrategy(
                n_tables=n_tables, hash_size=hash_size, n_probe=n_probe, seed=seed
            )
        elif mode_enum == VectorMode.LSH_INT8:
            from sqlitesearch.vector.strategy_lsh_int8 import LSHInt8Strategy

            self._strategy = LSHInt8Strategy(
                n_tables=n_tables, hash_size=hash_size, n_probe=n_probe, seed=seed
            )
        elif mode_enum == VectorMode.IVF:
            from sqlitesearch.vector.strategy_ivf import IVFStrategy

            self._strategy = IVFStrategy(
                n_clusters=n_clusters, n_probe_clusters=n_probe_clusters, seed=seed
            )
        elif mode_enum == VectorMode.HNSW:
            from sqlitesearch.vector.strategy_hnsw import HNSWStrategy

            self._strategy = HNSWStrategy(
                m=m,
                ef_construction=ef_construction,
                ef_search=ef_search,
                seed=seed,
                disk_backed=disk_backed,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Let the strategy size its bulk inserts for the backend too (#13).
        self._strategy._max_vars = self._max_vars
        self._cache_vectors_in_memory = not getattr(self._strategy, "use_sqlite_rerank", False)

        self._init_db()
        self._validate_schema_compat()

    def _get_conn(self) -> sqlite3.Connection:
        """Get thread-local database connection."""
        if not hasattr(self._local, "conn"):
            conn = connect(
                self.db_path,
                backend=self.backend,
                auth_token=self.auth_token,
                replica_path=self.replica_path,
            )
            self._local.conn = conn
            with self._conn_lock:
                self._all_conns.add(conn)
        return self._local.conn

    def _init_db(self) -> None:
        """Initialize database schema."""
        conn = self._get_conn()
        cursor = conn.cursor()

        # Build column definitions
        keyword_cols = [f', "{field}" TEXT' for field in self.keyword_fields]
        numeric_cols = [f', "{field}" REAL' for field in self.numeric_fields]
        date_cols = [f', "{field}" TEXT' for field in self.date_fields]
        extra_sql = "\n".join(keyword_cols + numeric_cols + date_cols)

        # Main documents table
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS docs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_json TEXT NOT NULL,
                vector_hash BLOB{extra_sql}
            )
        """)

        # Metadata table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value BLOB
            )
        """)

        # Field indexes
        for field in self.keyword_fields:
            cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_vec_{field} ON docs ("{field}")')
        for field in self.numeric_fields:
            cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_vec_num_{field} ON docs ("{field}")')
        for field in self.date_fields:
            cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_vec_date_{field} ON docs ("{field}")')

        # Unique index on the user id field enables upsert-by-id so a shared
        # docs table is deduplicated across the text and vector index (#2).
        if self.id_field and self.id_field != "id":
            cursor.execute(
                f'CREATE UNIQUE INDEX IF NOT EXISTS uidx_docs_id ON docs ("{self.id_field}")'
            )

        # Strategy-specific tables
        self._strategy.init_tables(cursor)

        conn.commit()

    # --- Schema persistence / reopen validation (issue #28) ---

    _SCHEMA_KEY = "schema:vector"

    def _schema_record(self) -> dict[str, Any]:
        return {
            "kind": "vector",
            "mode": self._mode.value,
            "keyword_fields": list(self.keyword_fields),
            "numeric_fields": list(self.numeric_fields),
            "date_fields": list(self.date_fields),
            "id_field": self.id_field,
            "format_version": META_FORMAT_VERSION,
        }

    def _read_persisted_schema(self) -> dict[str, Any] | None:
        try:
            cursor = self._get_conn().cursor()
            cursor.execute("SELECT value FROM metadata WHERE key = ?", (self._SCHEMA_KEY,))
            row = cursor.fetchone()
        except Exception:
            # metadata may be unreadable on a libsql embedded replica whose local
            # snapshot hasn't pulled the table yet: writes forward to the primary
            # but reads serve the pre-sync local copy, so the table looks missing.
            # Treat any read failure as "no persisted schema" so reopen/validation
            # is a no-op rather than a hard error at construction (issue #28).
            return None
        if not row:
            return None
        try:
            rec = loads_json(row["value"])
        except ValueError:
            return None
        return rec if isinstance(rec, dict) else None

    def _write_schema(self, cursor: sqlite3.Cursor) -> None:
        cursor.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            (self._SCHEMA_KEY, dumps_json(self._schema_record())),
        )

    def _validate_schema_compat(self) -> None:
        """On reopen, refuse constructor args incompatible with the on-disk index.

        Mode/field/id_field drift used to fail later with a confusing
        ``no such column`` or silently return nothing (issue #28). Hyperparameters
        that are safe to adopt (LSH n_tables/hash_size, HNSW m/ef_construction,
        dimension) are restored from disk and are not validated here.
        """
        rec = self._read_persisted_schema()
        if not rec:
            return  # fresh file; schema is written on first fit
        want = self._schema_record()
        # mode and the field/id layout must match exactly.
        for key in ("mode", "keyword_fields", "numeric_fields", "date_fields", "id_field"):
            if rec.get(key) != want[key]:
                raise ValueError(
                    f"Cannot reopen vector index: constructor {key!r}={want[key]!r} "
                    f"does not match the persisted index ({rec.get(key)!r}). The "
                    "index was built with different settings; clear() and re-fit, "
                    "or reopen with the original constructor arguments."
                )

    def count(self, filter_dict: dict[str, Any] | None = None) -> int:
        """Return the number of documents in the index.

        With a ``filter_dict``, count only the vector rows matching it (the same
        semantics used by the filtered-search planner).
        """
        conn = self._get_conn()
        cursor = conn.cursor()
        if filter_dict:
            return self._count_filtered(cursor, filter_dict)
        # Scope to vector-bearing rows so a shared/hybrid file (issue #2) does
        # not report the union of text-only and vector rows (issue #29).
        cursor.execute("SELECT COUNT(*) as count FROM docs WHERE vector_hash IS NOT NULL")
        row = cursor.fetchone()
        return row["count"]

    def _is_empty(self) -> bool:
        """Check whether this index has any *vector* rows.

        Counts rows carrying a vector rather than all of ``docs`` so that a
        VectorSearchIndex can be fitted into a file whose ``docs`` table was
        already populated (with NULL vector_hash) by a TextSearchIndex
        (shared/hybrid file, issue #2).
        """
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) as count FROM docs WHERE vector_hash IS NOT NULL")
        return cursor.fetchone()["count"] == 0

    def fit(
        self,
        vectors: np.ndarray,
        payload: list[dict[str, Any]],
    ) -> "VectorSearchIndex":
        """
        Index the provided vectors with payload documents.

        Only works if the index is empty. Use add() to append documents.
        """
        if not self._is_empty():
            raise ValueError(
                "Index already contains documents. "
                "Use clear() to reset the index or add() to append documents."
            )
        return self._add_vectors(vectors, payload, is_fit=True)

    def add(
        self,
        vector: np.ndarray,
        doc: dict[str, Any],
    ) -> "VectorSearchIndex":
        """Add a single vector with document to the index."""
        vectors = np.asarray(vector, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        return self._add_vectors(vectors, [doc], is_fit=False)

    def _add_vectors(
        self,
        vectors: np.ndarray,
        payload: list[dict[str, Any]],
        is_fit: bool = False,
    ) -> "VectorSearchIndex":
        """Internal method to add vectors to the index."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError(f"Vectors must be 2D array, got shape {vectors.shape}")

        if len(vectors) != len(payload):
            raise ValueError(
                f"Number of vectors ({len(vectors)}) must match "
                f"number of payload documents ({len(payload)})"
            )

        # Validate id_field presence up front (issue #23): a doc missing the id
        # field used to insert a NULL-id orphan and then KeyError partway through,
        # leaving half-written state for the next commit to pick up.
        if self.id_field and self.id_field != "id":
            missing = [i for i, d in enumerate(payload) if d.get(self.id_field) is None]
            if missing:
                raise ValueError(
                    f"payload document(s) at index {missing[:5]} are missing the "
                    f"id_field {self.id_field!r}; cannot index."
                )

        with self._write_lock:
            return self._add_vectors_locked(vectors, payload, is_fit)

    def _add_vectors_locked(
        self,
        vectors: np.ndarray,
        payload: list[dict[str, Any]],
        is_fit: bool,
    ) -> "VectorSearchIndex":
        # On a cold reopen of a NON-empty index, the in-memory state (dimension,
        # strategy params, and for caching modes the vector cache) is empty even
        # though the index on disk is not. Load the persisted state before the
        # first-time check below: otherwise save_params() would overwrite the
        # saved graph / projections / centroids with empty defaults, and
        # add_to_index() would then rebuild from just the new chunk (clobbering
        # everything fit previously). Same cold-load dance search() performs --
        # but only when there is actually persisted state to reload. An empty
        # index has nothing to reload, and querying the not-yet-synced schema of
        # a fresh libsql embedded replica would raise "no such table".
        if self._dimension is None and not self._is_empty():
            self._load_metadata()
            if self._cache_vectors_in_memory:
                self._load_vector_cache()

        # Dimension validation (issue #23): reject a wrong-dim vector before any
        # SQL runs. Previously the bad row was INSERTed first and the strategy
        # crashed on a matmul, leaving the poison row in an open transaction that
        # the next successful add() would commit -- permanently bricking the
        # index.
        if self._dimension is not None and vectors.shape[1] != self._dimension:
            raise ValueError(
                f"Vector dimension {vectors.shape[1]} does not match index "
                f"dimension {self._dimension}"
            )

        # Initialize dimension + strategy params if first time (genuinely empty index)
        if self._dimension is None:
            self._dimension = vectors.shape[1]
            if hasattr(self._strategy, "set_dimension"):
                self._strategy.set_dimension(self._dimension)

            conn = self._get_conn()
            cursor = conn.cursor()
            cursor.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("dimension", dumps_json(self._dimension)),
            )
            self._strategy.save_params(cursor)
            self._write_schema(cursor)
            conn.commit()

        conn = self._get_conn()
        cursor = conn.cursor()

        # Build column lists
        filter_cols = (
            [f'"{field}"' for field in self.keyword_fields]
            + [f'"{field}"' for field in self.numeric_fields]
            + [f'"{field}"' for field in self.date_fields]
        )
        all_cols = ["doc_json", "vector_hash"] + filter_cols

        # Prepare doc rows
        doc_rows = []
        for vector, doc in zip(vectors, payload):
            doc_for_json = {}
            for key, value in doc.items():
                if isinstance(value, (date, datetime)):
                    doc_for_json[key] = value.isoformat()
                else:
                    doc_for_json[key] = value
            doc_json = json.dumps(doc_for_json)
            vector_bytes = vector.tobytes()

            keyword_vals = [doc.get(field) for field in self.keyword_fields]
            # Canonicalise the id column value (issue #29): under TEXT affinity
            # an int 1 and a float 1.0 would otherwise store as "1" vs "1.0" --
            # two distinct rows for one logical id, so a later upsert duplicates
            # instead of updating. Storing the canonical form keeps them merged.
            if self.id_field and self.id_field in self.keyword_fields:
                idx = self.keyword_fields.index(self.id_field)
                if keyword_vals[idx] is not None:
                    keyword_vals[idx] = normalize_id_value(keyword_vals[idx])
            numeric_vals = [doc.get(field) for field in self.numeric_fields]
            date_vals = []
            for field in self.date_fields:
                value = doc.get(field)
                if isinstance(value, (date, datetime)):
                    date_vals.append(value.isoformat())
                else:
                    date_vals.append(value)

            doc_rows.append([doc_json, vector_bytes] + keyword_vals + numeric_vals + date_vals)

        # Existing vector nodes for the incoming id_field values (issue #21): an
        # upsert-by-id on an id that already has a vector must update that node
        # in place rather than appending a duplicate, which would otherwise
        # desync node count from vector rows and brick every search after reopen.
        existing_ids: set[int] = set()
        if self.id_field and self.id_field != "id":
            existing_ids = self._existing_vector_rowids(cursor, payload)

        try:
            # Insert docs and collect IDs. bulk_insert_returning_ids collapses
            # the inserts into chunked multi-row statements, which matters for
            # the libsql/Turso backend where each statement is a network
            # round-trip (issue #3) -- the old per-row loop was one round-trip
            # per document.
            if self.id_field and self.id_field != "id":
                # Shared/hybrid file (#2): upsert by the user id so we reuse rows
                # a TextSearchIndex may already have written, filling
                # vector_hash, rather than duplicating them.
                id_col = f'"{self.id_field}"'
                bulk_upsert(
                    cursor, "docs", all_cols, doc_rows, id_col, all_cols, max_vars=self._max_vars
                )
                key_vals = [doc.get(self.id_field) for doc in payload]
                id_map = fetch_ids_by_key(cursor, "docs", id_col, key_vals, max_vars=self._max_vars)
                doc_ids = [id_map[normalize_id_value(v)] for v in key_vals]
            else:
                doc_ids = bulk_insert_returning_ids(
                    cursor, "docs", all_cols, doc_rows, max_vars=self._max_vars
                )

            # Build strategy index
            if is_fit:
                self._strategy.build_index(cursor, vectors, doc_ids)
            else:
                self._strategy.add_to_index(
                    cursor, vectors, doc_ids, existing_ids=existing_ids
                )
        except Exception:
            # Roll back any partial writes so a failed ingest never leaves
            # half-committed state for a later commit to pick up (issue #23).
            conn.rollback()
            # The in-memory graph may have been partially mutated before the
            # strategy raised; force a reload from the rolled-back disk state.
            if hasattr(self._strategy, "_graph_loaded"):
                self._strategy._graph_loaded = False
            raise

        conn.commit()

        if self._cache_vectors_in_memory:
            # Update in-memory vector cache. Existing ids (updates) are refreshed
            # in place so the cache row count tracks the vector row count (#21).
            new_norms = np.linalg.norm(vectors, axis=1).astype(np.float32)
            new_norms = np.where(new_norms == 0, 1.0, new_norms)
            new_docs = []
            for doc_row in doc_rows:
                doc = json.loads(doc_row[0])
                doc = self._convert_dates(doc)
                new_docs.append(doc)

            if self._cached_vectors is None:
                self._cached_vectors = vectors.copy()
                self._cached_vector_norms = new_norms
                self._cached_doc_ids = list(doc_ids)
                self._cached_docs = new_docs
                self._id_to_cache_idx = {did: i for i, did in enumerate(doc_ids)}
            else:
                append_idx: list[int] = []
                for i, did in enumerate(doc_ids):
                    cache_idx = self._id_to_cache_idx.get(did) if self._id_to_cache_idx else None
                    if cache_idx is not None:
                        self._cached_vectors[cache_idx] = vectors[i]
                        self._cached_vector_norms[cache_idx] = new_norms[i]
                        self._cached_docs[cache_idx] = new_docs[i]
                    else:
                        append_idx.append(i)
                if append_idx:
                    ap_vecs = vectors[append_idx]
                    ap_norms = new_norms[append_idx]
                    ap_ids = [doc_ids[i] for i in append_idx]
                    ap_docs = [new_docs[i] for i in append_idx]
                    offset = len(self._cached_doc_ids)
                    self._cached_vectors = np.vstack([self._cached_vectors, ap_vecs])
                    self._cached_vector_norms = np.concatenate([
                        self._cached_vector_norms,
                        ap_norms,
                    ])
                    self._cached_doc_ids.extend(ap_ids)
                    self._cached_docs.extend(ap_docs)
                    for j, did in enumerate(ap_ids):
                        self._id_to_cache_idx[did] = offset + j

        self._filter_cache.clear()
        return self

    def _existing_vector_rowids(self, cursor: sqlite3.Cursor, payload: list[dict[str, Any]]) -> set[int]:
        """Rowids of incoming id_field values that already carry a vector.

        Used to route an upsert-by-id through the strategies' update path
        instead of appending a duplicate node/bucket (issue #21). Text-only
        shared rows (NULL vector_hash) are excluded -- they are new vector nodes.
        """
        keys = [
            normalize_id_value(v) if v is not None else v
            for v in (doc.get(self.id_field) for doc in payload)
        ]
        id_col = f'"{self.id_field}"'
        ids: set[int] = set()
        for i in range(0, len(keys), self._max_vars):
            chunk = keys[i : i + self._max_vars]
            ph = ",".join(["?"] * len(chunk))
            cursor.execute(
                f"SELECT id FROM docs WHERE {id_col} IN ({ph}) AND vector_hash IS NOT NULL",
                chunk,
            )
            ids.update(row["id"] for row in cursor.fetchall())
        return ids


    def clear(self) -> "VectorSearchIndex":
        """Clear all *vector* data from the index.

        In a shared/hybrid file (a TextSearchIndex on the same db_path), this
        removes only the vector side: rows shared with the text index keep their
        row but lose ``vector_hash`` (so text search still finds them), while
        rows that exist only for the vector index are deleted (issue #19).
        Vector-owned metadata is dropped; the text schema record is preserved.
        """
        conn = self._get_conn()
        cursor = conn.cursor()
        with self._write_lock:
            has_fts = cursor.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='docs_fts'"
            ).fetchone() is not None
            if has_fts:
                # Shared rows (also indexed by FTS): keep the row, drop the vector.
                cursor.execute(
                    "UPDATE docs SET vector_hash = NULL "
                    "WHERE vector_hash IS NOT NULL "
                    "AND id IN (SELECT docid FROM docs_fts)"
                )
            # Remaining vector-bearing rows are vector-only: remove them.
            cursor.execute("DELETE FROM docs WHERE vector_hash IS NOT NULL")

            # Strategy tables (lsh_buckets / ivf_* / hnsw_*).
            self._strategy.clear_index(cursor)

            # Vector-owned metadata. Leave any text schema record intact.
            cursor.execute("DELETE FROM metadata WHERE key IN ('dimension', ?)", (self._SCHEMA_KEY,))
            cursor.execute(
                "DELETE FROM metadata WHERE key LIKE 'lsh_%' "
                "OR key LIKE 'ivf_%' OR key = 'random_vectors'"
            )

            self._dimension = None
            self._cached_vectors = None
            self._cached_vector_norms = None
            self._cached_doc_ids = None
            self._cached_docs = None
            self._id_to_cache_idx = None
            self._filter_cache.clear()

            conn.commit()
        return self

    def search(
        self,
        query_vector: np.ndarray,
        filter_dict: dict[str, Any] | None = None,
        num_results: int = 10,
        output_ids: bool = False,
    ) -> list[dict[str, Any]]:
        """Search the index with the given query vector.

        When a ``filter_dict`` is supplied, a cardinality-aware planner picks
        the strategy: for selective filters (matching at most
        ``exact_filter_threshold`` vectors) it skips the ANN index and runs an
        exact cosine rerank over the filtered subset (always correct); for
        non-selective filters it uses the ANN path with adaptive over-fetch so
        the post-filter result set isn't starved. Unfiltered search is
        unchanged.
        """
        if filter_dict is None:
            filter_dict = {}

        query_vector = np.asarray(query_vector, dtype=np.float32).flatten()

        with self._write_lock:
            # Serialise against concurrent add()/clear() in the same process so a
            # read never observes the cache arrays mid-resize (issue #22).
            return self._search_locked(query_vector, filter_dict, num_results, output_ids)

    def _search_locked(
        self,
        query_vector: np.ndarray,
        filter_dict: dict[str, Any],
        num_results: int,
        output_ids: bool,
    ) -> list[dict[str, Any]]:
        if self._dimension is None:
            self._load_metadata()

        if self._dimension is None:
            return []

        if self._cache_vectors_in_memory and self._cached_vectors is None:
            self._load_vector_cache()

        if query_vector.shape[0] != self._dimension:
            raise ValueError(
                f"Query vector dimension {query_vector.shape[0]} "
                f"does not match index dimension {self._dimension}"
            )

        conn = self._get_conn()
        cursor = conn.cursor()

        # No filter: standard ANN path (unchanged, no planner overhead).
        if not filter_dict:
            search_unfiltered = getattr(self._strategy, "search_unfiltered", None)
            if search_unfiltered is not None:
                results = search_unfiltered(
                    cursor,
                    query_vector,
                    num_results,
                    output_ids,
                    self.id_field,
                    self._convert_dates,
                )
                if results is not None:
                    return results
            candidate_ids = self._strategy.find_candidates(cursor, query_vector)
            if not candidate_ids:
                return []
            return self._rerank(cursor, query_vector, candidate_ids, num_results, output_ids)

        # Filtered path: cardinality-aware planner. Compile the filter once
        # and reuse the matching id set for exact search or ANN post-filtering.
        filtered_ids = self._enumerate_filtered_ids(cursor, filter_dict)
        filtered_count = len(filtered_ids)
        if filtered_count == 0:
            return []

        threshold = (
            _DEFAULT_EXACT_FILTER_THRESHOLD
            if self._exact_filter_threshold is None
            else self._exact_filter_threshold
        )

        if filtered_count <= threshold:
            # Selective filter: exact cosine over the filtered subset. Cheap
            # because vectors are cached in memory and _rerank already does
            # exact cosine over an arbitrary id set.
            return self._rerank(cursor, query_vector, filtered_ids, num_results, output_ids)

        # Non-selective filter: ANN candidates -> filter -> adaptive over-fetch.
        return self._filtered_ann_search(
            cursor, query_vector, filter_dict, filtered_ids, num_results, output_ids
        )

    def _filtered_ann_search(
        self,
        cursor: sqlite3.Cursor,
        query_vector: np.ndarray,
        filter_dict: dict[str, Any],
        filtered_ids: set[int],
        num_results: int,
        output_ids: bool,
    ) -> list[dict[str, Any]]:
        """Filtered ANN search widened until the result set is large enough.

        Mirrors Milvus "iterative filter" / pgvector "iterative index scans": if
        the survivors are fewer than ``num_results``, bump the candidate budget
        and retry. The widened budget is passed via the ``override`` kwarg rather
        than mutating the shared strategy object, so it never leaks across
        concurrent searches (the strategy is shared across threads; connections
        are thread-local).

        HNSW uses node-skipping traversal (Phase 2): the allowed id set is
        enumerated once and pushed into the graph walk, so disqualified subtrees
        are skipped in a single pass instead of post-filtering many passes.
        LSH/IVF have no graph, so they gather candidates and post-filter.
        """
        knob, cap = self._ann_budget_knob_and_cap()

        if self._mode == VectorMode.HNSW:
            n_nodes = getattr(self._strategy, "_n_nodes", 0) or 0
            if n_nodes and len(filtered_ids) / n_nodes >= _DEFAULT_HNSW_BROAD_FILTER_RATIO:
                return self._filtered_ann_search_by_intersection(
                    cursor,
                    query_vector,
                    filtered_ids,
                    num_results,
                    output_ids,
                    knob,
                    cap,
                )

            allowed = self._hnsw_filter_mask(cursor, filter_dict, filtered_ids)
            current = self._strategy.ef_search
            candidates: set[int] = set()
            while True:
                candidates = self._strategy.find_candidates(
                    cursor,
                    query_vector,
                    override={knob: current},
                    filter_ids=allowed,
                )
                if len(candidates) >= num_results or current >= cap:
                    break
                nxt = min(current * 2, cap)
                if nxt <= current:
                    break  # can't widen further
                current = nxt
            if not candidates:
                return []
            return self._rerank(cursor, query_vector, candidates, num_results, output_ids)

        # LSH / IVF: widen the budget via override, then post-filter.
        return self._filtered_ann_search_by_intersection(
            cursor, query_vector, filtered_ids, num_results, output_ids, knob, cap
        )

    def _filtered_ann_search_by_intersection(
        self,
        cursor: sqlite3.Cursor,
        query_vector: np.ndarray,
        filtered_ids: set[int],
        num_results: int,
        output_ids: bool,
        knob: str,
        cap: int,
    ) -> list[dict[str, Any]]:
        """Run ANN normally, then intersect candidates with cached filter ids."""
        current = getattr(self._strategy, knob)
        survivors: set[int] = set()
        while True:
            candidate_ids = self._strategy.find_candidates(
                cursor, query_vector, override={knob: current}
            )
            survivors = candidate_ids & filtered_ids
            if len(survivors) >= num_results or current >= cap:
                break
            nxt = min(current * 2, cap)
            if nxt <= current:
                break  # can't widen further
            current = nxt
        if not survivors:
            return []
        return self._rerank(cursor, query_vector, survivors, num_results, output_ids)

    def _ann_budget_knob_and_cap(self) -> tuple[str, int]:
        """Return (strategy attribute to widen, max useful value) by mode."""
        if self._mode == VectorMode.HNSW:
            n_nodes = getattr(self._strategy, "_n_nodes", 0) or 0
            return ("ef_search", min(max(n_nodes, 1), 10_000))
        if self._mode == VectorMode.IVF:
            centroids = getattr(self._strategy, "_centroids", None)
            cap = len(centroids) if centroids is not None else 4
            return ("n_probe_clusters", max(cap, 1))
        # LSH: n_probe beyond ~2 adds no probe keys (1-/2-bit flips), so the
        # retry converges fast; selective filters are handled by the exact
        # branch anyway.
        return ("n_probe", 2)

    # --- Shared internal methods ---

    def _chunked_in_query(self, cursor, sql_template, ids_list, extra_params=None, chunk_size=None):
        if extra_params is None:
            extra_params = []
        # Respect the backend's variable limit (900 for sqlite3, 30000 for the
        # libsql/Turso network backend) instead of a hardcoded 900.
        if chunk_size is None:
            chunk_size = self._max_vars
        all_rows = []
        for i in range(0, len(ids_list), chunk_size):
            chunk = ids_list[i : i + chunk_size]
            placeholders = ",".join("?" * len(chunk))
            sql = sql_template.format(placeholders=placeholders)
            cursor.execute(sql, chunk + extra_params)
            all_rows.extend(cursor.fetchall())
        return all_rows

    def _build_field_predicate(self, field: str, value: Any) -> tuple[str | None, list]:
        """Build a WHERE fragment for one field, WITHOUT the ``id IN (...)`` anchor.

        Returns ``(fragment, params)`` where ``fragment`` is one of:
          - ``(None, [])``   -> matches nothing (e.g. an empty list value); the
            caller should short-circuit to an empty result.
          - ``("", [])``     -> no constraint on this field (skip it).
          - ``("<sql>", params)`` -> e.g. ``('"category" = ?', ['x'])``.
        """
        if field in self.keyword_fields:
            if value is None:
                return (f'"{field}" IS NULL', [])
            if isinstance(value, (list, tuple, set)):
                # Multi-value membership: field matches ANY of these values.
                values = list(value)
                if not values:
                    # Empty list matches nothing.
                    return (None, [])
                # Canonicalise id_field values so an int/float mix still matches
                # the canonical form stored at insert time (issue #29).
                if field == self.id_field:
                    values = [normalize_id_value(v) if v is not None else v for v in values]
                ph = ", ".join("?" for _ in values)
                return (f'"{field}" IN ({ph})', values)
            # The id column stores the canonical form (issue #29); normalise the
            # scalar probe so an int 1 matches a value originally inserted as 1.0.
            if field == self.id_field:
                value = normalize_id_value(value)
            return (f'"{field}" = ?', [value])

        if field in self.numeric_fields:
            return self._build_typed_predicate(field, value, convert_date=False)

        if field in self.date_fields:
            return self._build_typed_predicate(field, value, convert_date=True)

        # Unknown field: ignore (same as the legacy per-field loop).
        return ("", [])

    def _build_typed_predicate(
        self, field: str, value: Any, *, convert_date: bool
    ) -> tuple[str | None, list]:
        """Build a WHERE fragment for a numeric/date field.

        ``convert_date`` converts ``date``/``datetime`` values to ISO strings
        (date columns are stored as TEXT). Mirrors the legacy numeric/date
        filter behaviour exactly.
        """
        if value is None:
            return (f'"{field}" IS NULL', [])
        if is_range_filter(value):
            conds: list[str] = []
            params: list = []
            for op, op_value in value:
                if op in OPERATORS and op_value is not None:
                    if convert_date and isinstance(op_value, (date, datetime)):
                        op_value = op_value.isoformat()
                    conds.append(f'"{field}" {op} ?')
                    params.append(op_value)
            if not conds:
                return ("", [])  # no usable condition -> no constraint
            return (" AND ".join(conds), params)
        # scalar equality
        if convert_date and isinstance(value, (date, datetime)):
            value = value.isoformat()
        return (f'"{field}" = ?', [value])

    def _build_filter_where(self, filter_dict: dict[str, Any]) -> tuple[str | None, list]:
        """Compose the full WHERE clause for a ``filter_dict`` (AND-combined).

        Like :meth:`_build_field_predicate`, returns ``(None, [])`` when the
        filter provably matches nothing, ``("", [])`` for no constraint, or a
        ready ``("<sql>", params)`` fragment. No ``id IN (...)`` anchor.
        """
        fragments: list[str] = []
        params: list = []
        for field, value in filter_dict.items():
            frag, field_params = self._build_field_predicate(field, value)
            if frag is None:
                return (None, [])  # matches nothing
            if frag:
                fragments.append(frag)
                params.extend(field_params)
        if not fragments:
            return ("", [])
        return (" AND ".join(fragments), params)

    def _filtered_vector_where(self, fragment: str | None, params: list) -> tuple[str | None, list]:
        """Scope a filter fragment to vector-bearing rows.

        Adds ``vector_hash IS NOT NULL`` so text-only rows from a shared
        (hybrid) ``docs`` table are excluded (#2). ``fragment=None`` (matches
        nothing) is passed through as a sentinel.
        """
        if fragment is None:
            return (None, [])
        if not fragment:
            return ("vector_hash IS NOT NULL", params)
        return (f"{fragment} AND vector_hash IS NOT NULL", params)

    def _filter_cache_key(self, filter_dict: dict[str, Any]) -> tuple:
        return tuple(
            sorted((field, self._freeze_filter_value(value)) for field, value in filter_dict.items())
        )

    def _freeze_filter_value(self, value: Any) -> Any:
        if isinstance(value, (date, datetime)):
            return ("date", value.isoformat())
        if is_range_filter(value):
            return (
                "range",
                tuple((op, self._freeze_filter_value(op_value)) for op, op_value in value),
            )
        if isinstance(value, (list, tuple, set)):
            frozen = [self._freeze_filter_value(v) for v in value]
            return ("in", tuple(sorted(frozen, key=repr)))
        try:
            hash(value)
        except TypeError:
            return ("repr", repr(value))
        return value

    def _filter_cache_entry(
        self, cursor: sqlite3.Cursor, filter_dict: dict[str, Any]
    ) -> dict[str, Any]:
        key = self._filter_cache_key(filter_dict)
        entry = self._filter_cache.get(key)
        if entry is not None:
            return entry

        ids = self._enumerate_filtered_ids_uncached(cursor, filter_dict)
        entry = {"ids": ids}
        if len(self._filter_cache) >= self._filter_cache_max_entries:
            self._filter_cache.pop(next(iter(self._filter_cache)))
        self._filter_cache[key] = entry
        return entry

    def _hnsw_filter_mask(
        self,
        cursor: sqlite3.Cursor,
        filter_dict: dict[str, Any],
        filtered_ids: set[int],
    ) -> set[int] | np.ndarray:
        entry = self._filter_cache_entry(cursor, filter_dict)
        mask = entry.get("hnsw_mask")
        if mask is not None:
            return mask

        id_to_idx = getattr(self._strategy, "_id_to_idx", None)
        n_nodes = getattr(self._strategy, "_n_nodes", 0) or 0
        if id_to_idx is None or n_nodes <= 0:
            return filtered_ids

        mask = np.zeros(n_nodes, dtype=bool)
        for did in filtered_ids:
            idx = id_to_idx.get(did)
            if idx is not None:
                mask[idx] = True
        entry["hnsw_mask"] = mask
        return mask

    def _count_filtered(self, cursor: sqlite3.Cursor, filter_dict: dict[str, Any]) -> int:
        """Count vector rows matching ``filter_dict`` (no candidate anchor)."""
        return len(self._enumerate_filtered_ids(cursor, filter_dict))

    def _enumerate_filtered_ids(
        self, cursor: sqlite3.Cursor, filter_dict: dict[str, Any]
    ) -> set[int]:
        """Return all vector-row ids matching ``filter_dict`` (no candidate anchor)."""
        return self._filter_cache_entry(cursor, filter_dict)["ids"]

    def _enumerate_filtered_ids_uncached(
        self, cursor: sqlite3.Cursor, filter_dict: dict[str, Any]
    ) -> set[int]:
        """Return all vector-row ids matching ``filter_dict`` without cache."""
        where, params = self._filtered_vector_where(*self._build_filter_where(filter_dict))
        if where is None:
            return set()
        cursor.execute(f"SELECT id FROM docs WHERE {where}", params)
        return {row["id"] for row in cursor.fetchall()}

    def _apply_filters(
        self,
        cursor: sqlite3.Cursor,
        candidate_ids: set[int],
        filter_dict: dict[str, Any],
        allowed_ids: set[int] | None = None,
    ) -> set[int]:
        """Intersect ``candidate_ids`` with the docs matching ``filter_dict``."""
        if not filter_dict or not candidate_ids:
            return candidate_ids

        if allowed_ids is not None:
            return candidate_ids & allowed_ids

        fragment, params = self._build_filter_where(filter_dict)
        if fragment is None:
            return set()  # empty-list value matches nothing

        ids_list = list(candidate_ids)
        if fragment:
            sql = f"SELECT id FROM docs WHERE id IN ({{placeholders}}) AND {fragment}"
            extra_params = params
        else:
            sql = "SELECT id FROM docs WHERE id IN ({placeholders})"
            extra_params = []
        rows = self._chunked_in_query(cursor, sql, ids_list, extra_params=extra_params)
        return {row["id"] for row in rows}

    def _rerank(self, cursor, query_vector, candidate_ids, num_results, output_ids):
        if not candidate_ids:
            return []

        rank_candidate_ids = getattr(self._strategy, "rank_candidate_ids", None)
        if rank_candidate_ids is not None and not self._cache_vectors_in_memory:
            candidate_ids = rank_candidate_ids(
                cursor,
                query_vector,
                candidate_ids,
                num_results,
            )
            if not candidate_ids:
                return []

        rerank_sqlite_vector_rows = getattr(self._strategy, "rerank_sqlite_vector_rows", None)
        if rerank_sqlite_vector_rows is not None and not self._cache_vectors_in_memory:
            ids_list = list(candidate_ids)
            rows = self._chunked_in_query(
                cursor,
                "SELECT id, vector_hash FROM docs "
                "WHERE id IN ({placeholders}) AND vector_hash IS NOT NULL",
                ids_list,
            )
            if not rows:
                return []
            top_ids = rerank_sqlite_vector_rows(
                query_vector,
                rows,
                num_results,
            )
            if not top_ids:
                return []
            return self._fetch_docs_by_ids(cursor, top_ids, output_ids)

        if self._cached_vectors is not None and self._id_to_cache_idx is not None:
            cache_indices = [
                self._id_to_cache_idx[did] for did in candidate_ids if did in self._id_to_cache_idx
            ]
            if not cache_indices:
                return []

            cache_indices = np.array(cache_indices)
            candidate_matrix = self._cached_vectors[cache_indices]
            candidate_norms = (
                self._cached_vector_norms[cache_indices]
                if self._cached_vector_norms is not None
                else None
            )
        else:
            ids_list = list(candidate_ids)
            # Rerank query pulls only the vectors, NOT doc_json: at LSH scale a
            # query can have thousands of candidates, and transferring every
            # doc payload out of SQLite just to discard all but num_results of
            # them dominates the no-cache latency. doc_json for the winners is
            # fetched separately below via _fetch_docs_by_ids.
            rows = self._chunked_in_query(
                cursor,
                "SELECT id, vector_hash FROM docs "
                "WHERE id IN ({placeholders}) AND vector_hash IS NOT NULL",
                ids_list,
            )
            if not rows:
                return []
            cache_indices = None
            doc_ids_fb = [row["id"] for row in rows]
            # Parse the float32 vectors in one shot: concatenate the raw BLOB
            # bytes and reshape, instead of a per-row np.frombuffer + np.stack
            # (a Python-level loop with one allocation per candidate).
            blobs = [row["vector_hash"] for row in rows]
            dim = len(blobs[0]) // 4
            candidate_matrix = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(
                len(blobs), dim
            )
            candidate_norms = None

        # Vectorized cosine similarity
        query_norm = np.linalg.norm(query_vector)
        if query_norm == 0:
            similarities = np.zeros(len(candidate_matrix), dtype=np.float32)
        elif candidate_norms is not None:
            similarities = (candidate_matrix @ query_vector) / (candidate_norms * query_norm)
        else:
            query_normalized = query_vector / query_norm
            norms = np.linalg.norm(candidate_matrix, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            normalized_matrix = candidate_matrix / norms
            similarities = normalized_matrix @ query_normalized

        if num_results < len(similarities):
            top_indices = np.argpartition(similarities, -num_results)[-num_results:]
            top_indices = top_indices[np.argsort(similarities[top_indices])[::-1]]
        else:
            top_indices = np.argsort(similarities)[::-1]

        if cache_indices is None:
            # No-cache path: the rerank only read vectors, so fetch doc_json for
            # the (<=num_results) winners in one query that preserves order.
            # No score>0 cutoff (issue #29): a query can legitimately have its
            # true nearest neighbour at slightly negative cosine similarity.
            top_ids = [doc_ids_fb[idx] for idx in top_indices]
            return self._fetch_docs_by_ids(cursor, top_ids, output_ids)

        results = []
        for idx in top_indices:
            # Keep the top ``num_results`` by similarity regardless of sign: the
            # old ``score > 0`` filter could return fewer (or zero) results even
            # when valid neighbours existed (issue #29).
            ci = cache_indices[idx]
            doc = self._cached_docs[ci].copy()
            doc_id = self._cached_doc_ids[ci]

            if output_ids:
                result_id = doc.get(self.id_field, doc_id) if self.id_field else doc_id
                doc = {**doc, "_id": result_id}
            results.append(doc)

        return results

    def _fetch_docs_by_ids(self, cursor, doc_ids, output_ids):
        rows = self._chunked_in_query(
            cursor,
            "SELECT id, doc_json FROM docs WHERE id IN ({placeholders})",
            list(doc_ids),
        )
        docs_by_id = {row["id"]: row["doc_json"] for row in rows}
        results = []
        for doc_id in doc_ids:
            doc_json = docs_by_id.get(doc_id)
            if doc_json is None:
                continue
            doc = self._convert_dates(json.loads(doc_json))
            if output_ids:
                result_id = doc.get(self.id_field, doc_id) if self.id_field else doc_id
                doc = {**doc, "_id": result_id}
            results.append(doc)
        return results

    def _load_vector_cache(self) -> None:
        conn = self._get_conn()
        cursor = conn.cursor()
        # Only rows that actually carry a vector. In a shared (hybrid) file the
        # text index may have written rows with a NULL vector_hash; skip those
        # so a cold load doesn't try to np.frombuffer(None) (issue #2).
        cursor.execute(
            "SELECT id, doc_json, vector_hash FROM docs WHERE vector_hash IS NOT NULL ORDER BY id"
        )
        rows = cursor.fetchall()
        if not rows:
            return

        doc_ids = []
        docs = []
        vectors_list = []
        for row in rows:
            doc_ids.append(row["id"])
            doc = json.loads(row["doc_json"])
            doc = self._convert_dates(doc)
            docs.append(doc)
            vectors_list.append(np.frombuffer(row["vector_hash"], dtype=np.float32))

        self._cached_vectors = np.stack(vectors_list)
        self._cached_vector_norms = np.linalg.norm(
            self._cached_vectors, axis=1
        ).astype(np.float32)
        self._cached_vector_norms = np.where(
            self._cached_vector_norms == 0,
            1.0,
            self._cached_vector_norms,
        )
        self._cached_doc_ids = doc_ids
        self._cached_docs = docs
        self._id_to_cache_idx = {did: i for i, did in enumerate(doc_ids)}

        # Sync vectors to strategy if it needs them (e.g., HNSW)
        self._sync_vectors_to_strategy()

    def _sync_vectors_to_strategy(self) -> None:
        """Give the strategy a reference to the vector cache if it needs one.

        For HNSW the nav vectors must be arranged in the graph's *build order*
        (``_doc_ids``, persisted -- issue #20): node ``i`` walks ``_vectors[i]``
        and resolves to ``_doc_ids[i]``. The cache itself is in id order (fine
        for the exact rerank), so we rearrange into build order here using the
        persisted doc_id list. Reordering fixes the silent recall collapse that
        happened whenever fit order differed from ``ORDER BY id``.
        """
        from sqlitesearch.vector.strategy_hnsw import HNSWStrategy

        if not (hasattr(self._strategy, "_vectors") and self._cached_vectors is not None):
            return
        if not isinstance(self._strategy, HNSWStrategy):
            return

        build_doc_ids = self._strategy._doc_ids
        if build_doc_ids and self._id_to_cache_idx is not None:
            # Map each build-order node to its cache row, then reorder.
            rows = [self._id_to_cache_idx[did] for did in build_doc_ids if did in self._id_to_cache_idx]
            if len(rows) == len(build_doc_ids):
                arr = np.asarray(rows, dtype=np.intp)
                self._strategy._vectors = HNSWStrategy._normalize(self._cached_vectors[arr])
                self._strategy._id_to_idx = {did: i for i, did in enumerate(build_doc_ids)}
                return
        # Fallback (no persisted build order, or it doesn't line up with the
        # cache): keep the cache's id order, matching the old behaviour.
        self._strategy._vectors = HNSWStrategy._normalize(self._cached_vectors)
        self._strategy._doc_ids = self._cached_doc_ids
        self._strategy._id_to_idx = self._id_to_cache_idx

    def _load_metadata(self) -> None:
        conn = self._get_conn()
        cursor = conn.cursor()

        cursor.execute("SELECT value FROM metadata WHERE key = 'dimension'")
        row = cursor.fetchone()
        if row:
            self._dimension = loads_json(row["value"])

        self._strategy.load_params(cursor)

    def _convert_dates(self, doc: dict[str, Any]) -> dict[str, Any]:
        if not self.date_fields:
            return doc

        for field in self.date_fields:
            if field in doc and doc[field] is not None:
                value = doc[field]
                if isinstance(value, str):
                    has_time = "T" in value or " " in value
                    if has_time:
                        try:
                            doc[field] = datetime.fromisoformat(value)
                        except ValueError:
                            pass
                    else:
                        try:
                            doc[field] = date.fromisoformat(value)
                        except ValueError:
                            pass
        return doc

    def close(self) -> None:
        """Close the database connections.

        Connections are thread-local, so this closes every connection the index
        has opened across all threads (issue #29), not just the calling thread's.
        """
        close_strategy = getattr(self._strategy, "close", None)
        if close_strategy is not None:
            close_strategy()
        with self._conn_lock:
            conns = list(self._all_conns)
            self._all_conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass
        if hasattr(self._local, "conn"):
            # The calling thread's conn was in the set above; drop the handle.
            delattr(self._local, "conn")

    def __enter__(self) -> "VectorSearchIndex":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
