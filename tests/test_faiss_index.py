import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

faiss = pytest.importorskip("faiss", reason="Install the faiss extra")
from readams.evaluation.ann import BenchmarkConfig, benchmark_vectors
from readams.retrieval.faiss_index import FaissIndex, IndexConfig, ItemVectors


@pytest.fixture(autouse=True)
def one_faiss_thread():
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    yield
    faiss.omp_set_num_threads(previous)


@pytest.mark.parametrize("similarity", ["dot", "cosine"])
def test_flat_matches_brute_force_for_batched_and_filtered_search(similarity: str):
    rng = np.random.default_rng(42)
    ids = rng.permutation(np.r_[np.arange(40) * 120 + 11, 2**63 - 1])
    vectors = rng.normal(size=(len(ids), 7)).astype(np.float32)
    queries = rng.normal(size=(8, 7)).astype(np.float32)
    original_vectors, original_queries = vectors.copy(), queries.copy()
    index = FaissIndex.build(ids, vectors, IndexConfig(similarity=similarity))
    if similarity == "cosine":
        vectors_reference = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        queries_reference = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    else:
        vectors_reference = vectors
        queries_reference = queries
    assert index.dimension == 7
    for allowed in (None, [int(ids[i]) for i in (1, 25, 0, 25, 38)] + [0]):
        keep = (
            np.ones(len(ids), dtype=bool) if allowed is None else np.isin(ids, allowed)
        )
        scores = queries_reference @ vectors_reference[keep].T
        top = np.argsort(-scores, axis=1)[:, :5]
        result = index.search(queries, 5, allowed_item_ids=allowed)
        np.testing.assert_array_equal(result.item_ids, ids[keep][top])
        np.testing.assert_allclose(
            result.scores, np.take_along_axis(scores, top, axis=1), rtol=1e-5, atol=2e-6
        )
    np.testing.assert_array_equal(queries, original_queries)
    np.testing.assert_array_equal(vectors, original_vectors)


@pytest.mark.parametrize("algorithm", ["flat", "hnsw"])
def test_save_load_preserves_neighbors_and_rejects_changed_payload(
    tmp_path: Path, algorithm: str
):
    rng = np.random.default_rng(45)
    ids = rng.permutation(np.arange(90) * 10)
    vectors = rng.normal(size=(90, 6)).astype(np.float32)
    queries = vectors[:7].copy()
    config = IndexConfig(algorithm, "dot", hnsw_m=8, ef_construction=80, ef_search=100)
    index = FaissIndex.build(ids, vectors, config, source_sha256="vector-source")
    path = tmp_path / "model"
    index.save(path)
    loaded = FaissIndex.load(path)
    assert loaded.config == config
    assert loaded.source_sha256 == "vector-source"
    assert loaded.serialized_bytes == index.serialized_bytes > vectors.nbytes
    original = index.search(queries, 5, allowed_item_ids=ids[::2])
    result = loaded.search(queries, 5, allowed_item_ids=ids[::2])
    np.testing.assert_array_equal(original.item_ids, result.item_ids)
    np.testing.assert_array_equal(original.scores, result.scores)
    with pytest.raises(FileExistsError):
        index.save(path)
    with (path / "item_ids.npy").open("ab") as output:
        output.write(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        FaissIndex.load(path)


def test_hnsw_filters_shared_batches_without_mutating_default_search_effort():
    rng = np.random.default_rng(6)
    vectors = rng.normal(size=(256, 12)).astype(np.float32)
    queries = vectors[::15]
    ids = np.arange(256) * 13 + 3
    config = IndexConfig("hnsw", ef_search=12)
    graph = FaissIndex.build(ids, vectors, config)
    allowed = ids[::12]
    initial = graph.search(queries, 6, allowed_item_ids=allowed)
    actual = graph.search(queries, 6, allowed_item_ids=allowed, ef_search=512)
    repeated = graph.search(queries, 6, allowed_item_ids=allowed)
    np.testing.assert_array_equal(initial.item_ids, repeated.item_ids)
    reference = FaissIndex.build(ids, vectors, IndexConfig()).search(
        queries, 6, allowed_item_ids=allowed
    )
    np.testing.assert_array_equal(actual.item_ids, reference.item_ids)
    assert set(actual.item_ids.ravel()) <= set(allowed)
    assert all(len(set(row)) == len(row) for row in actual.item_ids)
    assert graph.config.ef_search == 12


@pytest.mark.parametrize("algorithm", ["flat", "hnsw"])
def test_empty_searches_and_catalogues_keep_two_dimensional_shapes(algorithm: str):
    config = IndexConfig(algorithm, "dot")
    empty = FaissIndex.build([], np.empty((0, 2)), config)
    assert empty.search([[1, 0]], 5).item_ids.shape == (1, 0)
    index = FaissIndex.build([12, 44], np.eye(2), config)
    assert index.search(np.empty((0, 2)), 5).scores.shape == (0, 2)
    assert index.search([[1, 0]], 5, allowed_item_ids=[]).scores.shape == (1, 0)
    assert index.search([[1, 0]], 5, allowed_item_ids=[111]).scores.shape == (1, 0)
    assert index.search([[1, 0]], 0).scores.shape == (1, 0)
    assert index.search([[1, 0]], 7, allowed_item_ids=[44, 44]).item_ids.tolist() == [
        [44]
    ]


def test_missing_native_neighbors_are_explicitly_padded():
    class PartialIndex:
        d = 2

        @staticmethod
        def search(vectors, k, *, params):
            return np.array([[4.0, -99.0]], dtype=np.float32), np.array([[0, -1]])

    index = FaissIndex(PartialIndex(), np.array([7, 87]), IndexConfig("hnsw", "dot"))
    result = index.search([[1.0, 0.0]], 2)
    assert result.item_ids.tolist() == [[7, -1]]
    assert result.scores.tolist() == [[4.0, -np.inf]]


@pytest.mark.parametrize(
    ("ids", "vectors", "match"),
    [
        ([1, 1], [[1.0, 0.0], [1.0, 1.0]], "unique"),
        ([-1], [[1.0, 0.0]], "nonnegative"),
        ([0.5], [[1.0, 0.0]], "nonnegative"),
        ([2**63], [[1.0, 0.0]], "nonnegative"),
        ([1, 2], [[1.0, 0.0]], "same length"),
        ([1], [[1.0, np.inf]], "finite"),
        ([1], [[0.0, 0.0]], "nonzero"),
    ],
)
def test_invalid_item_artifacts_fail_without_aliasing_ids(ids, vectors, match):
    with pytest.raises(ValueError, match=match):
        FaissIndex.build(ids, vectors, IndexConfig())


def test_query_validation_rejects_wrong_dimensions_and_flat_search_effort():
    index = FaissIndex.build([3, 4], np.eye(2), IndexConfig())
    with pytest.raises(ValueError, match="index dimension"):
        index.search([[1, 3, 4]], 2)
    with pytest.raises(ValueError, match="nonnegative integer"):
        index.search([[1, 3]], -1)
    with pytest.raises(ValueError, match="only to HNSW"):
        index.search([[1, 3]], 2, ef_search=80)


def test_exact_score_ties_allow_either_item_at_the_boundary():
    index = FaissIndex.build([70, 41, 30], [[1, 0], [1, 0], [0, 1]], IndexConfig())
    result = index.search([[1, 0]], 1)
    assert result.item_ids.item() in {41, 70}
    assert result.scores.item() == 1.0


def test_vector_benchmark_reproduces_accuracy_and_reports_matched_search_costs():
    rng = np.random.default_rng(123)
    vectors = rng.normal(size=(20, 5)).astype(np.float32)
    config = BenchmarkConfig(
        query_count=6,
        candidate_counts=(2, 40),
        search_efforts=(8, 32),
        batch_sizes=(1, 4),
        repeats=2,
        allowed_fraction=0.2,
    )
    items = ItemVectors(np.arange(20) + 100, vectors, "cosine")
    reports = [
        benchmark_vectors(items, vectors[:6], config, "test-digest") for _ in range(2)
    ]
    for report in reports:
        assert report["embeddings_sha256"] == "test-digest"
        assert len(report["results"]) == 24
        for row in report["results"]:
            size = 20 if row["profile"] == "full" else 4
            assert row["effective_k"] == min(row["k"], size)
            assert 0 <= row["recall_at_k"] <= row["returned_fraction"] <= 1
            assert 0 < row["batch_p50_ms"] <= row["batch_p95_ms"] <= row["batch_p99_ms"]
            assert row["queries_per_second"] > 0
            if row["algorithm"] == "flat":
                assert row["recall_at_k"] == 1
        assert (
            report["builds"]["hnsw"]["serialized_bytes_including_ids"]
            > report["builds"]["flat"]["serialized_bytes_including_ids"]
        )
    assert [r["recall_at_k"] for r in reports[0]["results"]] == [
        r["recall_at_k"] for r in reports[1]["results"]
    ]


def test_cli_builds_and_searches_persisted_index(tmp_path: Path):
    command = [sys.executable, "-c", "from readams import main; main()"]
    items, queries, allowed = (
        tmp_path / file for file in ("items.npz", "queries.npy", "allow.npy")
    )
    path, output = tmp_path / "index", tmp_path / "matches.npz"
    np.savez(
        items,
        item_ids=[75, 5, 29],
        embeddings=[[1, 0], [0, 1], [1, 1]],
        similarity="cosine",
    )
    np.save(queries, [[2, 0], [0, 2]])
    np.save(allowed, [5, 29])
    subprocess.run(
        [
            *command,
            "index-build",
            "--items",
            str(items),
            "--output-dir",
            str(path),
            "--algorithm",
            "hnsw",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            *command,
            "index-search",
            "--index",
            str(path),
            "--queries",
            str(queries),
            "--allowed-ids",
            str(allowed),
            "--output",
            str(output),
            "--k",
            "1",
            "--ef-search",
            "80",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["config"]["algorithm"] == "hnsw"
    assert len(manifest["source_embeddings_sha256"]) == 64
    with np.load(output, allow_pickle=False) as result:
        assert result["item_ids"].tolist() == [[29], [5]]
        assert result["scores"][:, 0].tolist() == pytest.approx([1 / np.sqrt(2), 1])
