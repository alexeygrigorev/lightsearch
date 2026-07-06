"""
TextSearchIndex - Persistent full-text search using SQLite FTS5.

This module provides a text search index backed by SQLite's FTS5 (Full-Text Search)
extension, enabling efficient BM25 ranking and boolean queries.
"""

import json
import sqlite3
import threading
from datetime import date, datetime
from typing import Any

from sqlitesearch.connection import (
    bulk_insert,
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
from sqlitesearch.tokenizer import Tokenizer


class TextSearchIndex:
    """
    A persistent text search index using SQLite FTS5.

    This index stores documents in a SQLite database and uses FTS5 for efficient
    full-text search with BM25 ranking.

    API matches minsearch.Index for easy migration:
    - __init__(text_fields, keyword_fields=None, numeric_fields=None, date_fields=None, id_field=None)
    - fit(docs) - Index documents (only if index is empty)
    - add(doc) - Add a single document to existing index
    - search(query, filter_dict=None, boost_dict=None, num_results=10, output_ids=False)

    Example:
        >>> index = TextSearchIndex(
        ...     text_fields=["title", "description"],
        ...     keyword_fields=["category"],
        ...     numeric_fields=["price", "rating"],
        ...     date_fields=["created_at"],
        ...     id_field="id",
        ...     db_path="search.db"
        ... )
        >>> index.fit([{"id": 1, "title": "Hello", "description": "World", "price": 100}])
        >>> results = index.search("hello", filter_dict={"price": [('>=', 50), ('<', 200)]})
    """

    def __init__(
        self,
        text_fields: list[str],
        keyword_fields: list[str] | None = None,
        numeric_fields: list[str] | None = None,
        date_fields: list[str] | None = None,
        id_field: str | None = None,
        db_path: str = "sqlitesearch.db",
        stemming: bool = False,
        tokenizer: Tokenizer | None = None,
        backend: str = "sqlite3",
        auth_token: str | None = None,
        replica_path: str | None = None,
    ):
        """
        Initialize the TextSearchIndex.

        Args:
            text_fields: List of field names to index with FTS5.
            keyword_fields: List of field names for exact filtering (not full-text searched).
            numeric_fields: List of field names for numeric range filtering.
            date_fields: List of field names for date range filtering.
            id_field: Field name to use as document ID. If None, auto-generates IDs.
            db_path: Path to the SQLite database file.
            stemming: If True, use Porter stemmer for better matching (e.g., "running" matches "run").
            tokenizer: Tokenizer instance for query processing. If None, uses a default
                tokenizer with English stop words. Pass Tokenizer() for no stop words,
                or Tokenizer(stop_words={'custom', 'words'}) for custom stop words.
        """
        self.text_fields = text_fields
        self.keyword_fields = list(keyword_fields) if keyword_fields is not None else []
        self.numeric_fields = list(numeric_fields) if numeric_fields is not None else []
        self.date_fields = list(date_fields) if date_fields is not None else []
        self.id_field = id_field
        self.db_path = db_path
        # A remote URL as db_path means a libsql embedded replica (set up in
        # connect()); treat it as the libsql backend so bulk inserts size for
        # the network.
        if is_remote_url(db_path) and backend == "sqlite3":
            backend = "libsql"
        self.backend = backend
        self.auth_token = auth_token
        self.replica_path = replica_path
        self._max_vars = max_sql_vars(backend)
        self.stemming = stemming
        self.tokenizer = tokenizer if tokenizer is not None else Tokenizer(stop_words="english")
        self._local = threading.local()
        # Registry of every connection opened (across threads) so close() can
        # release worker-thread connections too (issue #29).
        self._all_conns: set[Any] = set()
        self._conn_lock = threading.Lock()
        self._write_lock = threading.RLock()

        # Add id_field to keyword_fields if provided and not already there. Skip
        # the built-in "id" rowid column: it's already the PK, so adding a TEXT
        # column named "id" would clash with it ("duplicate column name").
        if self.id_field and self.id_field != "id" and self.id_field not in self.keyword_fields:
            self.keyword_fields.append(self.id_field)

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

        # Build keyword column definitions
        keyword_cols = []
        for field in self.keyword_fields:
            keyword_cols.append(f', "{field}" TEXT')
        keyword_sql = "\n".join(keyword_cols)

        # Build numeric column definitions
        numeric_cols = []
        for field in self.numeric_fields:
            numeric_cols.append(f', "{field}" REAL')
        numeric_sql = "\n".join(numeric_cols)

        # Build date column definitions (store as ISO 8601 strings for comparison)
        date_cols = []
        for field in self.date_fields:
            date_cols.append(f', "{field}" TEXT')
        date_sql = "\n".join(date_cols)

        # Create main documents table. The nullable vector_hash column is part
        # of the shared schema so that a TextSearchIndex and a VectorSearchIndex
        # can use the same `docs` table in one file (hybrid search, issue #2);
        # the text index just leaves it NULL.
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS docs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_json TEXT NOT NULL,
                vector_hash BLOB{keyword_sql}{numeric_sql}{date_sql}
            )
        """)

        # Shared metadata table (created by VectorSearchIndex too; IF NOT EXISTS
        # makes it safe to open either side first). Text stores its reopen
        # schema record under "schema:text" here (issue #28).
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value BLOB
            )
        """)

        # Create FTS5 virtual table
        # Note: tokenizer applies to both indexing AND querying
        fts_columns = ["docid"] + [f'"{col}"' for col in self.text_fields]
        fts_col_list = ", ".join(fts_columns)

        if self.stemming:
            tokenizer = "tokenize='porter unicode61'"
        else:
            tokenizer = "tokenize='unicode61'"

        cursor.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                {fts_col_list},
                {tokenizer}
            )
        """)

        # Create indexes on keyword fields for faster filtering
        for field in self.keyword_fields:
            cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_{field} ON docs ("{field}")')

        # Create indexes on numeric fields for faster filtering
        for field in self.numeric_fields:
            cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_num_{field} ON docs ("{field}")')

        # Create indexes on date fields for faster filtering
        for field in self.date_fields:
            cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_date_{field} ON docs ("{field}")')

        # Unique index on the user id field enables upsert-by-id so a shared
        # docs table is deduplicated across the text and vector index (#2).
        if self.id_field and self.id_field != "id":
            cursor.execute(
                f'CREATE UNIQUE INDEX IF NOT EXISTS uidx_docs_id ON docs ("{self.id_field}")'
            )

        conn.commit()

    def count(self) -> int:
        """Return the number of *text* documents in the index.

        Counts the FTS table, not ``docs``, so a shared/hybrid file (issue #2)
        reports only the text rows rather than the union with vector-only rows
        (issue #29).
        """
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) as count FROM docs_fts")
        row = cursor.fetchone()
        return row["count"]

    # --- Schema persistence / reopen validation (issue #28) ---

    _SCHEMA_KEY = "schema:text"

    def _schema_record(self) -> dict[str, Any]:
        return {
            "kind": "text",
            "text_fields": list(self.text_fields),
            "keyword_fields": list(self.keyword_fields),
            "numeric_fields": list(self.numeric_fields),
            "date_fields": list(self.date_fields),
            "id_field": self.id_field,
            "stemming": self.stemming,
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

        The FTS table keeps whatever tokenizer it was created with, so a
        ``stemming`` mismatch used to be silently ignored (queries tokenized with
        the old setting), and field drift led to ``no such column`` on the next
        fit (issue #28).
        """
        rec = self._read_persisted_schema()
        if not rec:
            return  # fresh file; schema is written on first fit
        want = self._schema_record()
        for key in ("text_fields", "keyword_fields", "numeric_fields", "date_fields", "id_field", "stemming"):
            if rec.get(key) != want[key]:
                raise ValueError(
                    f"Cannot reopen text index: constructor {key!r}={want[key]!r} "
                    f"does not match the persisted index ({rec.get(key)!r}). The "
                    "index was built with different settings; clear() and re-fit, "
                    "or reopen with the original constructor arguments."
                )


    def _is_empty(self) -> bool:
        """Check whether this index has any *text* entries.

        Checks the FTS table rather than ``docs`` so that a TextSearchIndex can
        be fitted into a file whose ``docs`` table was already populated by a
        VectorSearchIndex (shared/hybrid file, issue #2) without tripping the
        "already contains documents" guard.
        """
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) as count FROM docs_fts")
        return cursor.fetchone()["count"] == 0

    def fit(self, docs: list[dict[str, Any]]) -> "TextSearchIndex":
        """
        Index the provided documents.

        Only works if the index is empty. Use add() to append documents.

        Args:
            docs: List of documents to index. Each document is a dictionary.

        Returns:
            self for method chaining.

        Raises:
            ValueError: If the index already contains documents.
        """
        if not self._is_empty():
            raise ValueError(
                "Index already contains documents. "
                "Use clear() to reset the index or add() to append documents."
            )

        return self._add_docs(docs)

    def add(self, doc: dict[str, Any]) -> "TextSearchIndex":
        """
        Add a single document to the index.

        Args:
            doc: Document to add. Must be a dictionary.

        Returns:
            self for method chaining.
        """
        return self._add_docs([doc])

    def _add_docs(self, docs: list[dict[str, Any]]) -> "TextSearchIndex":
        """Internal method to add documents to the index."""
        if not docs:
            return self

        # Validate id_field presence up front (issue #23): a doc missing the id
        # field used to insert a NULL-id row then KeyError, leaving the already-
        # upserted docs in an open transaction for the next commit to pick up.
        if self.id_field and self.id_field != "id":
            missing = [i for i, d in enumerate(docs) if d.get(self.id_field) is None]
            if missing:
                raise ValueError(
                    f"document(s) at index {missing[:5]} are missing the id_field "
                    f"{self.id_field!r}; cannot index."
                )

        with self._write_lock:
            conn = self._get_conn()
            cursor = conn.cursor()

            # Build column lists including keyword, numeric, and date fields
            filter_cols = (
                [f'"{field}"' for field in self.keyword_fields]
                + [f'"{field}"' for field in self.numeric_fields]
                + [f'"{field}"' for field in self.date_fields]
            )
            all_cols = ["doc_json"] + filter_cols
            fts_cols = ["docid"] + [f'"{field}"' for field in self.text_fields]

            # Prepare all rows
            doc_rows = []
            fts_text_per_doc = []

            for doc in docs:
                # Convert date/datetime objects to ISO format for JSON serialization
                doc_for_json = {}
                for key, value in doc.items():
                    if isinstance(value, (date, datetime)):
                        doc_for_json[key] = value.isoformat()
                    else:
                        doc_for_json[key] = value
                doc_json = json.dumps(doc_for_json)

                keyword_vals = [doc.get(field) for field in self.keyword_fields]
                # Canonicalise the id column value (issue #29): under TEXT
                # affinity an int 1 and a float 1.0 would otherwise store as
                # "1" vs "1.0" -- two rows for one logical id, so a re-fit or
                # upsert duplicates instead of updating. Storing the canonical
                # form keeps them merged.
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

                doc_rows.append([doc_json] + keyword_vals + numeric_vals + date_vals)
                fts_text_per_doc.append([str(doc.get(field, "")) for field in self.text_fields])

            try:
                # Insert into the docs table. bulk_insert collapses each chunk of
                # rows into one multi-row INSERT, which matters for the
                # libsql/Turso backend where every statement is a network
                # round-trip (issue #3).
                if self.id_field and self.id_field != "id":
                    # Shared/hybrid file (#2): upsert by the user id so we reuse
                    # the rows a VectorSearchIndex may already have written (and
                    # don't duplicate on re-fit). Don't touch vector_hash.
                    id_col = f'"{self.id_field}"'
                    bulk_upsert(cursor, "docs", all_cols, doc_rows, id_col, all_cols, max_vars=self._max_vars)
                    key_vals = [doc.get(self.id_field) for doc in docs]
                    id_map = fetch_ids_by_key(cursor, "docs", id_col, key_vals, max_vars=self._max_vars)
                    doc_ids = [id_map[normalize_id_value(v)] for v in key_vals]
                    # Drop any stale FTS rows for these ids so a re-fit/update
                    # doesn't duplicate.
                    for i in range(0, len(doc_ids), self._max_vars):
                        chunk = doc_ids[i : i + self._max_vars]
                        ph = ",".join(["?"] * len(chunk))
                        cursor.execute(f"DELETE FROM docs_fts WHERE docid IN ({ph})", chunk)
                else:
                    doc_ids = bulk_insert_returning_ids(cursor, "docs", all_cols, doc_rows, max_vars=self._max_vars)

                # Batch insert into FTS5 table, keyed by the ids just assigned.
                fts_rows = [[doc_ids[i]] + fts_text for i, fts_text in enumerate(fts_text_per_doc)]
                bulk_insert(cursor, "docs_fts", fts_cols, fts_rows, max_vars=self._max_vars)

                # Persist the reopen schema on first population (issue #28).
                self._write_schema(cursor)
            except Exception:
                # Roll back partial writes so a failed ingest leaves nothing
                # behind for a later commit (issue #23).
                conn.rollback()
                raise

            conn.commit()
            return self

    def clear(self) -> "TextSearchIndex":
        """
        Clear all documents from the index.

        Returns:
            self for method chaining.
        """
        conn = self._get_conn()
        cursor = conn.cursor()
        with self._write_lock:
            # Scope deletes to the text side so a shared/hybrid file's vector
            # index survives (issue #19). Clear all FTS content, then drop only
            # docs rows that have no vector (text-only); shared rows keep their
            # row + vector for the vector index.
            cursor.execute("DELETE FROM docs_fts")
            cursor.execute("DELETE FROM docs WHERE vector_hash IS NULL")
            # Drop the text schema record so the file can be re-fitted with new
            # text settings; leave any vector schema record intact.
            cursor.execute("DELETE FROM metadata WHERE key = ?", (self._SCHEMA_KEY,))

            conn.commit()
        return self

    def search(
        self,
        query: str,
        filter_dict: dict[str, Any] | None = None,
        boost_dict: dict[str, float] | None = None,
        num_results: int = 10,
        output_ids: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Search the index with the given query.

        Args:
            query: The search query string. Supports FTS5 query syntax.
            filter_dict: Dictionary of filters. Can include:
                - Keyword fields: {"field": "value"} for exact match
                - Keyword fields: {"field": ["a", "b"]} for IN/OR (match any value)
                - Numeric fields: {"field": [('>=', 100), ('<', 200)]} for range filters
                - Numeric fields: {"field": 100} for exact match
                - Date fields: {"field": [('>=', date(...)), ('<', date(...))]} for range filters
                - Any field: {"field": None} for null/missing values
            boost_dict: Dictionary of boost scores for text fields.
            num_results: Maximum number of results to return.
            output_ids: If True, adds an '_id' field with the document id
                (the ``id_field`` value, or the internal row id).

        Returns:
            List of documents matching the search criteria, ranked by relevance.
        """
        if filter_dict is None:
            filter_dict = {}
        if boost_dict is None:
            boost_dict = {}

        # Handle empty query - return empty results
        if not query or not query.strip():
            return []

        conn = self._get_conn()
        cursor = conn.cursor()

        # Build FTS5 query with boosts
        fts_query = self._build_fts_query(query, boost_dict)

        if not fts_query or not fts_query.strip():
            return []

        # Per-column BM25 weights (issue #25): the first column is the rowid echo
        # ``docid`` (weight 0, not real content), the rest are text_fields in
        # table order, weighted by boost_dict (default 1.0). Passing these to
        # ``bm25()`` is the only way a non-zero boost actually affects ranking;
        # before this the query was scored with plain unweighted bm25().
        weight_params = [0.0] + [float(boost_dict.get(f, 1.0)) for f in self.text_fields]
        weight_placeholders = ", ".join(["?"] * len(weight_params))
        bm25_expr = f"bm25(docs_fts, {weight_placeholders})"

        # Build WHERE clause for filters (keyword, numeric, date)
        where_clauses = []
        where_params = []

        for field, value in filter_dict.items():
            if field in self.keyword_fields:
                # Keyword field filters (exact match or IN/OR for list/tuple/set)
                if value is None:
                    where_clauses.append(f'd."{field}" IS NULL')
                elif isinstance(value, (list, tuple, set)):
                    # Multi-value membership: field matches ANY of these values.
                    values = list(value)
                    if not values:
                        # Empty list matches nothing.
                        where_clauses.append("0")
                    else:
                        # Canonicalise id_field values so an int/float mix still
                        # matches the canonical form stored at insert (issue #29).
                        if field == self.id_field:
                            values = [
                                normalize_id_value(v) if v is not None else v for v in values
                            ]
                        placeholders = ", ".join("?" for _ in values)
                        where_clauses.append(f'd."{field}" IN ({placeholders})')
                        where_params.extend(values)
                else:
                    # The id column stores the canonical form (issue #29); a
                    # value inserted as 1.0 must match a filter given as int 1.
                    if field == self.id_field:
                        value = normalize_id_value(value)
                    where_clauses.append(f'd."{field}" = ?')
                    where_params.append(value)

            elif field in self.numeric_fields:
                # Numeric field filters (exact match or range)
                where_clauses, where_params = self._add_numeric_filter(
                    where_clauses, where_params, field, value
                )

            elif field in self.date_fields:
                # Date field filters (exact match or range)
                where_clauses, where_params = self._add_date_filter(
                    where_clauses, where_params, field, value
                )

        where_sql = " AND " + " AND ".join(where_clauses) if where_clauses else ""

        if where_clauses:
            # With filters: need to join before limiting. Params bind in SQL
            # text order: bm25 weights (SELECT), then the MATCH term (WHERE),
            # then filter params, then the LIMIT.
            search_query = f"""
                SELECT
                    f.docid,
                    d.doc_json,
                    {bm25_expr} AS score
                FROM docs_fts f
                JOIN docs d ON f.docid = d.id
                WHERE docs_fts MATCH ?{where_sql}
                ORDER BY score
                LIMIT ?
            """
            cursor.execute(
                search_query, weight_params + [fts_query] + where_params + [num_results]
            )
        else:
            # No filters: rank in FTS5 first, then join only top results.
            search_query = f"""
                SELECT
                    top.docid,
                    d.doc_json
                FROM (
                    SELECT docid, {bm25_expr} AS score
                    FROM docs_fts
                    WHERE docs_fts MATCH ?
                    ORDER BY score
                    LIMIT ?
                ) top
                JOIN docs d ON top.docid = d.id
                ORDER BY top.score
            """
            cursor.execute(search_query, weight_params + [fts_query, num_results])

        rows = cursor.fetchall()

        results = []
        for row in rows:
            doc = json.loads(row["doc_json"])
            # Convert ISO date strings back to date/datetime objects
            doc = self._convert_dates(doc)
            if output_ids:
                # Consistent with VectorSearchIndex: emit the id under "_id"
                # (namespaced, so it never clobbers a user's "id" field) and
                # preserve the original type rather than int-casting (issue #29).
                if self.id_field:
                    result_id = doc.get(self.id_field, row["docid"])
                else:
                    result_id = row["docid"]
                doc["_id"] = result_id
            results.append(doc)

        return results

    def _convert_dates(self, doc: dict[str, Any]) -> dict[str, Any]:
        """
        Convert ISO date strings back to date/datetime objects for date_fields.

        Args:
            doc: Document with potentially ISO formatted date strings.

        Returns:
            Document with date fields converted back to date/datetime objects.
        """
        if not self.date_fields:
            return doc

        for field in self.date_fields:
            if field in doc and doc[field] is not None:
                value = doc[field]
                if isinstance(value, str):
                    # Check if string contains time component (has 'T' or ' ')
                    has_time = "T" in value or " " in value

                    if has_time:
                        # Parse as datetime
                        try:
                            doc[field] = datetime.fromisoformat(value)
                        except ValueError:
                            pass
                    else:
                        # Parse as date only
                        try:
                            doc[field] = date.fromisoformat(value)
                        except ValueError:
                            pass
        return doc

    def _add_numeric_filter(
        self,
        where_clauses: list[str],
        where_params: list[Any],
        field: str,
        value: Any,
    ) -> tuple[list[str], list[Any]]:
        """
        Add a numeric filter to the WHERE clause.

        Supports:
        - None/missing values: {"field": None}
        - Exact match: {"field": 100}
        - Range filters: {"field": [('>=', 100), ('<', 200)]}

        Returns:
            Tuple of (updated where_clauses, updated where_params).
        """
        if value is None:
            where_clauses.append(f'd."{field}" IS NULL')
        elif is_range_filter(value):
            # Range filter: [('>=', 100), ('<', 200)]
            for op, op_value in value:
                if op in OPERATORS and op_value is not None:
                    where_clauses.append(f'd."{field}" {op} ?')
                    where_params.append(op_value)
        else:
            # Exact match
            where_clauses.append(f'd."{field}" = ?')
            where_params.append(value)

        return where_clauses, where_params

    def _add_date_filter(
        self,
        where_clauses: list[str],
        where_params: list[Any],
        field: str,
        value: Any,
    ) -> tuple[list[str], list[Any]]:
        """
        Add a date filter to the WHERE clause.

        Supports:
        - None/missing values: {"field": None}
        - Exact match: {"field": date(...)} or {"field": "2024-01-15"}
        - Range filters: {"field": [('>=', date(...)), ('<', date(...))]}

        Returns:
            Tuple of (updated where_clauses, updated where_params).
        """
        if value is None:
            where_clauses.append(f'd."{field}" IS NULL')
        elif is_range_filter(value):
            # Range filter: [('>=', date(...)), ('<', date(...))]
            for op, op_value in value:
                if op in OPERATORS and op_value is not None:
                    # Convert date/datetime to ISO format string for comparison
                    if isinstance(op_value, (date, datetime)):
                        op_value = op_value.isoformat()
                    where_clauses.append(f'd."{field}" {op} ?')
                    where_params.append(op_value)
        else:
            # Exact match - convert date/datetime to ISO format
            if isinstance(value, (date, datetime)):
                value = value.isoformat()
            where_clauses.append(f'd."{field}" = ?')
            where_params.append(value)

        return where_clauses, where_params

    def _build_fts_query(self, query: str, boost_dict: dict[str, float]) -> str:
        """
        Build an FTS5 query with boost weights.

        Args:
            query: The raw query string.
            boost_dict: Field -> boost weight mapping.

        Returns:
            An FTS5 query string.
        """
        query_terms = self._extract_query_terms(query)

        # Note: empty queries are handled in search() method
        if not boost_dict:
            # OR query - any term matches (better recall)
            return " OR ".join(query_terms)

        # Build boosted query for each field
        parts = []

        for field in self.text_fields:
            boost = boost_dict.get(field, 1.0)
            if boost == 0:
                continue

            # Use OR within field for better recall
            field_query = " OR ".join(query_terms)
            parts.append(f'"{field}":({field_query})')

        return " OR ".join(parts) if parts else " OR ".join(query_terms)

    def _extract_query_terms(self, query: str) -> list[str]:
        """
        Extract search terms from a query string using the configured tokenizer.

        Uses self.tokenizer to split text, remove stop words, and optionally stem.
        Falls back to raw terms if all tokens are filtered out. Every fallback
        term is FTS5-escaped so a punctuation-only query (e.g. ``"???"``) becomes
        a safe phrase token instead of raising ``fts5: syntax error`` (issue #24).
        """
        tokens = [t for t in self.tokenizer.tokenize(query) if t]
        if tokens:
            return tokens
        # Fallback: if all terms were stop words or empty, use raw word matches.
        import re

        raw = re.findall(r"\w+", query.lower())
        if raw:
            return [self._escape_fts_query(t) for t in raw]
        # No usable terms at all (punctuation/symbols only). Phrase-quote the
        # raw query so MATCH gets a valid token and returns [] gracefully rather
        # than raising (issue #24). Empty/whitespace queries never reach here --
        # search() short-circuits them.
        return [self._escape_fts_query(query)]

    def _escape_fts_query(self, query: str) -> str:
        """
        Escape a term into an FTS5 phrase token safe to put in a MATCH expression.

        FTS5 special characters are literal inside a double-quoted phrase, with
        ``"`` itself escaped by doubling. ``"???"`` therefore parses as a (token-
        less) phrase and matches nothing instead of raising a syntax error.
        """
        escaped = query.replace('"', '""')
        return f'"{escaped}"'

    def close(self) -> None:
        """Close the database connections.

        Connections are thread-local, so this closes every connection the index
        has opened across all threads (issue #29), not just the calling thread's.
        """
        with self._conn_lock:
            conns = list(self._all_conns)
            self._all_conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass
        if hasattr(self._local, "conn"):
            delattr(self._local, "conn")

    def __enter__(self) -> "TextSearchIndex":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.close()
