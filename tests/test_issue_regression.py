"""Regression tests for the open-issue backlog (#19-#29).

Each test pins the behaviour fixed by one issue so the fix cannot silently
regress. Tests are hermetic (local sqlite3 files in temp dirs, no network) and
run under the default ``pytest`` selection (no ``integration`` mark).
"""

import os
import pickle
import stat
import tempfile
import threading

import numpy as np
import pytest

from sqlitesearch import TextSearchIndex, VectorSearchIndex
from sqlitesearch.connection import default_replica_path, normalize_id_value
from sqlitesearch.serde import loads_json, loads_ndarray


@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    try:
        os.unlink(path)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# #19: clear() on a shared/hybrid file must not delete the other index's data.
# ---------------------------------------------------------------------------


class TestIssue19SharedFileClear:
    def test_clear_vector_keeps_text(self, temp_db):
        docs = [{"doc_id": i, "title": f"doc {i}", "section": "x"} for i in range(5)]
        vecs = np.eye(5, 8, dtype=np.float32)

        text = TextSearchIndex(
            text_fields=["title"], keyword_fields=["section"], id_field="doc_id", db_path=temp_db
        )
        text.fit(docs)
        vec = VectorSearchIndex(keyword_fields=["section"], id_field="doc_id", db_path=temp_db)
        vec.fit(vecs, docs)

        assert text.count() == 5
        assert vec.count() == 5

        # Clearing the vector side must leave text rows searchable.
        vec.clear()
        assert vec.count() == 0
        assert text.count() == 5
        assert len(text.search("doc")) == 5

    def test_clear_text_keeps_vector(self, temp_db):
        docs = [{"doc_id": i, "title": f"doc {i}", "section": "x"} for i in range(5)]
        vecs = np.eye(5, 8, dtype=np.float32)

        text = TextSearchIndex(
            text_fields=["title"], keyword_fields=["section"], id_field="doc_id", db_path=temp_db
        )
        text.fit(docs)
        vec = VectorSearchIndex(keyword_fields=["section"], id_field="doc_id", db_path=temp_db)
        vec.fit(vecs, docs)

        text.clear()
        assert text.count() == 0
        assert vec.count() == 5
        assert len(vec.search(vecs[0], num_results=5)) == 5


# ---------------------------------------------------------------------------
# #20: HNSW persisted graph is keyed by build order; reload must not collapse
# recall when build order != id order.
# ---------------------------------------------------------------------------


class TestIssue20HNSWBuildOrder:
    def test_recall_survives_reopen_when_build_order_ne_id_order(self, temp_db):
        # Build order is reversed relative to numeric id order: doc with id 0 is
        # inserted last. A reload that re-keys by ``ORDER BY id`` would scramble
        # node->vector mapping and the self-search would miss.
        n = 50
        rng = np.random.default_rng(0)
        vecs = rng.standard_normal((n, 32)).astype(np.float32)
        order = list(range(n - 1, -1, -1))
        payload = [{"id": i, "section": "x"} for i in order]

        idx = VectorSearchIndex(
            mode="hnsw", keyword_fields=["section"], id_field="id", db_path=temp_db,
            m=16, ef_construction=200, ef_search=64,
        )
        idx.fit(vecs, payload)

        # Pick the vector that was inserted with id 0 (last in build order).
        target = vecs[order.index(0)]
        idx.close()

        reopened = VectorSearchIndex(
            mode="hnsw", keyword_fields=["section"], id_field="id", db_path=temp_db,
            m=16, ef_construction=200, ef_search=64,
        )
        results = reopened.search(target, num_results=1)
        assert results, "reopen returned no results (recall collapsed)"
        assert results[0]["id"] == 0


# ---------------------------------------------------------------------------
# #21: HNSW add() with an existing id_field value updates in place instead of
# appending a duplicate node that desyncs the graph and bricks search.
# ---------------------------------------------------------------------------


class TestIssue21HNSWUpsertById:
    def test_update_existing_id_does_not_corrupt(self, temp_db):
        n = 30
        rng = np.random.default_rng(1)
        vecs = rng.standard_normal((n, 16)).astype(np.float32)
        payload = [{"doc_id": i, "section": "x"} for i in range(n)]

        idx = VectorSearchIndex(
            mode="hnsw", keyword_fields=["section"], id_field="doc_id", db_path=temp_db,
            ef_search=64,
        )
        idx.fit(vecs, payload)

        # Re-add doc_id 5 with a *new* vector; must update, not duplicate.
        new_vec = rng.standard_normal(16).astype(np.float32)
        idx.add(new_vec, {"doc_id": 5, "section": "x"})

        idx.close()
        reopened = VectorSearchIndex(
            mode="hnsw", keyword_fields=["section"], id_field="doc_id", db_path=temp_db, ef_search=64
        )
        # count() must equal the number of distinct ids (no duplicate node).
        assert reopened.count() == n
        # And search works without IndexError, returning the updated vector.
        results = reopened.search(new_vec, num_results=5)
        assert len(results) >= 1
        assert results[0]["doc_id"] == 5


# ---------------------------------------------------------------------------
# #22: concurrent writers must not silently lose vectors. The in-process write
# lock serialises add()/search() across threads, and HNSW refuses a stale write
# whose on-disk generation has moved past the loaded one.
# ---------------------------------------------------------------------------


class TestIssue22ConcurrentWriters:
    def test_concurrent_adds_from_threads_all_land(self, temp_db):
        idx = VectorSearchIndex(mode="hnsw", id_field="id", db_path=temp_db, ef_search=64)
        base = np.zeros(16, dtype=np.float32)
        base[0] = 1.0
        idx.fit(base.reshape(1, -1), [{"id": 0}])

        def add_batch(start):
            for i in range(start, start + 10):
                v = np.zeros(16, dtype=np.float32)
                v[1] = 1.0
                idx.add(v, {"id": i})

        threads = [threading.Thread(target=add_batch, args=(s,)) for s in (1, 11, 21)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert idx.count() == 31  # 1 base + 30 added
        # Search must not raise and must return results.
        q = np.zeros(16, dtype=np.float32)
        q[1] = 1.0
        assert len(idx.search(q, num_results=5)) == 5

    def test_hnsw_stale_write_generation_refused(self, temp_db):
        idx = VectorSearchIndex(mode="hnsw", id_field="id", db_path=temp_db, ef_search=64)
        idx.fit(np.eye(1, 8, dtype=np.float32), [{"id": 0}])

        # Simulate a concurrent writer advancing the on-disk generation.
        conn = idx._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT value FROM hnsw_meta WHERE key = 'hnsw_generation'")
        gen = loads_json(cur.fetchone()["value"])
        cur.execute(
            "INSERT OR REPLACE INTO hnsw_meta (key, value) VALUES (?, ?)",
            ("hnsw_generation", __import__("sqlitesearch").serde.dumps_json(gen + 1)),
        )
        conn.commit()

        # This process still thinks it's at the old generation -> must refuse.
        with pytest.raises(RuntimeError):
            idx.add(np.eye(1, 8, dtype=np.float32)[0] + 0.1, {"id": 1})


# ---------------------------------------------------------------------------
# #23: a failed fit()/add() must leave no partial writes, and a wrong-dim
# vector or missing id_field must not brick the index.
# ---------------------------------------------------------------------------


class TestIssue23AtomicIngest:
    def test_wrong_dim_vector_rolls_back(self, temp_db):
        idx = VectorSearchIndex(id_field="id", db_path=temp_db)
        idx.fit(np.eye(3, 8, dtype=np.float32), [{"id": i} for i in range(3)])

        with pytest.raises(ValueError):
            idx.add(np.zeros(4, dtype=np.float32), {"id": 99})

        # Index is unchanged and still usable.
        assert idx.count() == 3
        assert len(idx.search(np.eye(8, dtype=np.float32)[0], num_results=2)) == 2

    def test_missing_id_field_rolls_back(self, temp_db):
        idx = VectorSearchIndex(id_field="doc_id", db_path=temp_db)
        idx.fit(np.eye(2, 8, dtype=np.float32), [{"doc_id": i} for i in range(2)])

        with pytest.raises(ValueError):
            idx.add(np.zeros(8, dtype=np.float32), {"no_id_here": 5})

        assert idx.count() == 2


# ---------------------------------------------------------------------------
# #24: a punctuation-only (or stop-word-only) FTS query must return [] rather
# than raising ``fts5: syntax error``.
# ---------------------------------------------------------------------------


class TestIssue24PunctuationQuery:
    @pytest.mark.parametrize("query", ["???", "!!!", "@#$%^", "the and", "..."])
    def test_does_not_crash(self, query, temp_db):
        idx = TextSearchIndex(text_fields=["title"], db_path=temp_db)
        idx.fit([{"title": "python programming"}, {"title": "machine learning"}])
        # No exception; empty (or near-empty) result set.
        results = idx.search(query)
        assert isinstance(results, list)


# ---------------------------------------------------------------------------
# #25: boost_dict must actually affect BM25 ranking via per-column weights.
# ---------------------------------------------------------------------------


class TestIssue25BoostDict:
    def test_boost_reorders_results(self, temp_db):
        docs = [
            {"id": 1, "title": "python python python", "body": "noise"},
            {"id": 2, "title": "noise", "body": "python python python"},
        ]
        idx = TextSearchIndex(text_fields=["title", "body"], id_field="id", db_path=temp_db)
        idx.fit(docs)

        boost_title = idx.search("python", boost_dict={"title": 10.0, "body": 0.1}, num_results=2)
        boost_body = idx.search("python", boost_dict={"title": 0.1, "body": 10.0}, num_results=2)

        assert boost_title[0]["id"] == 1  # term is in the boosted title field
        assert boost_body[0]["id"] == 2  # term is in the boosted body field


# ---------------------------------------------------------------------------
# #26: index metadata is never unpickled -- opening an untrusted .db is not RCE.
# ---------------------------------------------------------------------------


class TestIssue26NoPickleRCE:
    def test_loads_json_refuses_pickle(self):
        with pytest.raises(ValueError):
            loads_json(pickle.dumps({"evil": 1}))

    def test_loads_ndarray_refuses_pickle(self):
        with pytest.raises(ValueError):
            loads_ndarray(pickle.dumps(np.zeros(4)))

    def test_persisted_metadata_is_not_pickled(self, temp_db):
        idx = VectorSearchIndex(id_field="id", db_path=temp_db)
        idx.fit(np.eye(3, 8, dtype=np.float32), [{"id": i} for i in range(3)])
        idx.close()

        import sqlite3

        conn = sqlite3.connect(temp_db)
        cur = conn.cursor()
        cur.execute("SELECT key, value FROM metadata")
        rows = cur.fetchall()
        conn.close()

        assert rows, "no metadata persisted"
        for key, value in rows:
            # Pickle streams start with the protocol marker 0x80; JSON/envelope
            # values never do.
            assert value[:1] != b"\x80", f"metadata key {key!r} looks pickled"
            # And the value must decode through the pickle-free loader family.
            if key in ("dimension",):
                assert loads_json(value) == 8


# ---------------------------------------------------------------------------
# #27: the default embedded-replica path is per-user, mode 0o700, and per-pid.
# ---------------------------------------------------------------------------


class TestIssue27ReplicaPathSafety:
    def test_path_is_per_user_private_and_per_pid(self):
        path = default_replica_path("libsql://demo.turso.io")
        base = os.path.dirname(path)
        # Per-user base directory with restrictive permissions.
        if hasattr(os, "getuid"):
            assert f"sqlitesearch-{os.getuid()}" in base
            mode = stat.S_IMODE(os.stat(base).st_mode)
            assert mode == 0o700
        # Filename includes the pid so two processes don't share one replica.
        assert str(os.getpid()) in os.path.basename(path)


# ---------------------------------------------------------------------------
# #28: reopening with incompatible constructor args is detected and raised.
# ---------------------------------------------------------------------------


class TestIssue28ReopenValidation:
    def test_vector_mode_mismatch_raises(self, temp_db):
        VectorSearchIndex(mode="lsh", id_field="id", db_path=temp_db).fit(
            np.eye(2, 8, dtype=np.float32), [{"id": i} for i in range(2)]
        )
        with pytest.raises(ValueError):
            VectorSearchIndex(mode="hnsw", id_field="id", db_path=temp_db)

    def test_vector_field_mismatch_raises(self, temp_db):
        VectorSearchIndex(keyword_fields=["a"], id_field="id", db_path=temp_db).fit(
            np.eye(2, 8, dtype=np.float32), [{"id": i, "a": "x"} for i in range(2)]
        )
        with pytest.raises(ValueError):
            VectorSearchIndex(keyword_fields=["b"], id_field="id", db_path=temp_db)

    def test_text_field_mismatch_raises(self, temp_db):
        TextSearchIndex(text_fields=["title"], db_path=temp_db).fit([{"title": "x"}])
        with pytest.raises(ValueError):
            TextSearchIndex(text_fields=["body"], db_path=temp_db)

    def test_text_stemming_mismatch_raises(self, temp_db):
        TextSearchIndex(text_fields=["title"], stemming=False, db_path=temp_db).fit(
            [{"title": "x"}]
        )
        with pytest.raises(ValueError):
            TextSearchIndex(text_fields=["title"], stemming=True, db_path=temp_db)


# ---------------------------------------------------------------------------
# #29: assorted smaller correctness issues.
# ---------------------------------------------------------------------------


class TestIssue29Assorted:
    def test_29_1_count_scoped_per_index_on_shared_file(self, temp_db):
        docs = [{"doc_id": i, "title": f"t{i}"} for i in range(4)]
        vecs = np.eye(4, 8, dtype=np.float32)
        text = TextSearchIndex(text_fields=["title"], id_field="doc_id", db_path=temp_db)
        text.fit(docs)
        vec = VectorSearchIndex(id_field="doc_id", db_path=temp_db)
        vec.fit(vecs, docs)
        # Each side counts only its own rows, not the union.
        assert text.count() == 4
        assert vec.count() == 4

    def test_29_2_close_releases_worker_thread_connections(self, temp_db):
        idx = VectorSearchIndex(id_field="id", db_path=temp_db)
        idx.fit(np.eye(2, 8, dtype=np.float32), [{"id": i} for i in range(2)])

        opened: list = []

        def touch():
            opened.append(idx._get_conn())

        t = threading.Thread(target=touch)
        t.start()
        t.join()

        assert len(idx._all_conns) >= 2  # main + worker
        idx.close()
        assert idx._all_conns == set()

    def test_29_3_output_ids_key_is_consistent(self, temp_db):
        docs = [{"id": 7, "title": "python"}]
        vecs = np.eye(1, 8, dtype=np.float32)
        text = TextSearchIndex(text_fields=["title"], id_field="id", db_path=temp_db + ".t")
        text.fit(docs)
        vec = VectorSearchIndex(id_field="id", db_path=temp_db + ".v")
        vec.fit(vecs, docs)

        t_res = text.search("python", output_ids=True)
        v_res = vec.search(vecs[0], output_ids=True)
        assert t_res[0]["_id"] == 7
        assert v_res[0]["_id"] == 7

    def test_29_4_negative_cosine_neighbour_still_returned(self, temp_db):
        # Query is [1,0,...]; both indexed vectors have negative cosine to it.
        # The old ``score > 0`` cutoff dropped them entirely.
        idx = VectorSearchIndex(id_field="id", db_path=temp_db)
        vecs = np.array([[-1.0, 0.0], [-0.5, 0.5]], dtype=np.float32)
        idx.fit(vecs, [{"id": 0}, {"id": 1}])
        q = np.array([1.0, 0.0], dtype=np.float32)
        # Force the exact rerank path via a selective filter matching all.
        results = idx.search(q, filter_dict={"id": [0, 1]}, num_results=2)
        assert len(results) == 2

    def test_29_5_int_and_float_same_logical_id_dedup(self, temp_db):
        idx = VectorSearchIndex(id_field="doc_id", db_path=temp_db)
        idx.fit(np.eye(1, 8, dtype=np.float32), [{"doc_id": 1}])
        # Upsert the same logical id as a float 1.0 -> must update, not add a row.
        idx.add(np.eye(8, dtype=np.float32)[1], {"doc_id": 1.0})
        assert idx.count() == 1
        # And a filter by int matches the float-written id.
        results = idx.search(np.eye(8, dtype=np.float32)[1], filter_dict={"doc_id": 1})
        assert len(results) == 1

    def test_29_5_normalize_id_value_helper(self):
        assert normalize_id_value(1) == normalize_id_value(1.0) == "1"
        assert normalize_id_value(2.5) == "2.5"
        assert normalize_id_value("abc") == "abc"
        assert normalize_id_value(True) == "True"  # bool distinct from int 1

    def test_29_7_lsh_int8_add_then_reopen(self, temp_db):
        idx = VectorSearchIndex(mode="lsh_int8", id_field="id", db_path=temp_db, seed=0)
        idx.fit(np.eye(4, 8, dtype=np.float32), [{"id": i} for i in range(4)])
        idx.add(np.eye(8, dtype=np.float32)[4], {"id": 4})
        assert idx.count() == 5

        idx.close()
        reopened = VectorSearchIndex(mode="lsh_int8", id_field="id", db_path=temp_db, seed=0)
        assert reopened.count() == 5
        q = np.eye(8, dtype=np.float32)[2]
        results = reopened.search(q, num_results=1)
        assert results and results[0]["id"] == 2
        reopened.close()
