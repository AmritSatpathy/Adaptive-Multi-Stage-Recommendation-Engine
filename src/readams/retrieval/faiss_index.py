"""Immutable CPU FAISS indexes over raw item IDs."""

import json
from dataclasses import asdict, dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Self

import faiss
import numpy as np
from numpy.typing import ArrayLike, NDArray

from .baselines import ItemIds

Vectors = NDArray[np.float32]
Algorithm = Literal["flat", "hnsw"]
Similarity = Literal["cosine", "dot"]
_INDEX = "index.faiss"
_IDS = "item_ids.npy"


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


@dataclass(frozen=True)
class IndexConfig:
    algorithm: Algorithm = "flat"
    similarity: Similarity = "cosine"
    hnsw_m: int = 16
    ef_construction: int = 100
    ef_search: int = 64

    def __post_init__(self) -> None:
        if self.algorithm not in ("flat", "hnsw") or self.similarity not in (
            "cosine",
            "dot",
        ):
            raise ValueError("Expected flat or hnsw with cosine or dot similarity")
        if type(self.hnsw_m) is not int or not 2 <= self.hnsw_m < 2**30:
            raise ValueError(
                "HNSW M must be at least two with a 32-bit base-layer capacity"
            )
        if any(
            type(value) is not int or not 0 < value < 2**31
            for value in (self.ef_construction, self.ef_search)
        ):
            raise ValueError("HNSW effort parameters must be positive 32-bit integers")


@dataclass(frozen=True)
class SearchResult:
    """Descending scores and raw IDs, with -1 / -inf for missing neighbors."""

    item_ids: ItemIds
    scores: Vectors


@dataclass(frozen=True)
class ItemVectors:
    item_ids: ItemIds
    embeddings: Vectors
    similarity: Similarity

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read the NumPy archive emitted by the two-tower workflow."""
        with np.load(path, allow_pickle=False) as archive:
            try:
                item_ids = _raw_ids(archive["item_ids"])
                vectors = archive["embeddings"]
                similarity = archive["similarity"].item()
            except (KeyError, AttributeError) as exc:
                raise ValueError("Expected a two-tower item embedding archive") from exc
        if similarity not in ("cosine", "dot"):
            raise ValueError("Unsupported similarity in the item embedding archive")
        return cls(item_ids, vectors, similarity)


def _raw_ids(values: ArrayLike) -> ItemIds:
    ids = np.asarray(values)
    if ids.ndim != 1 or (
        ids.size
        and (ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids > 2**63 - 1))
    ):
        raise ValueError(
            "Item IDs must be a one-dimensional array of nonnegative int64 values"
        )
    return np.ascontiguousarray(ids, dtype=np.int64)


def _vectors(
    values: ArrayLike, similarity: Similarity, dimension: int | None = None
) -> Vectors:
    raw = np.asarray(values)
    if (
        raw.ndim != 2
        or not raw.shape[1]
        or raw.dtype.kind not in "fiu"
        or (dimension is not None and raw.shape[1] != dimension)
    ):
        raise ValueError(
            "Expected a real, two-dimensional vector matrix with the index dimension"
        )
    with np.errstate(over="ignore", invalid="ignore"):
        data = np.ascontiguousarray(raw, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Vectors must be finite float32 values")
    if similarity == "cosine":
        norms = np.linalg.norm(data.astype(np.float64), axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError("Cosine similarity requires nonzero vectors")
        data = np.ascontiguousarray(data / norms, dtype=np.float32)
    return data


class FaissIndex:
    """Dense FAISS positions are mapped one-to-one to sorted raw item IDs."""

    def __init__(
        self,
        native: faiss.Index,
        item_ids: ItemIds,
        config: IndexConfig,
        source_sha256: str | None = None,
    ) -> None:
        self._native = native
        self._item_ids = item_ids
        self._item_ids.setflags(write=False)
        self.config = config
        self.source_sha256 = source_sha256

    def __len__(self) -> int:
        return len(self._item_ids)

    @property
    def dimension(self) -> int:
        return self._native.d

    @property
    def item_ids(self) -> ItemIds:
        """Sorted raw IDs covered by this index."""
        return self._item_ids.view()

    @property
    def serialized_bytes(self) -> int:
        """Byte count for the serialized FAISS payload and raw ID values."""
        return int(faiss.serialize_index(self._native).nbytes + self._item_ids.nbytes)

    @classmethod
    def build(
        cls,
        ids: ArrayLike,
        embeddings: ArrayLike,
        config: IndexConfig,
        *,
        source_sha256: str | None = None,
    ) -> Self:
        item_ids = _raw_ids(ids)
        vectors = _vectors(embeddings, config.similarity)
        if len(item_ids) != len(vectors):
            raise ValueError("Item IDs and embedding rows must have the same length")
        order = np.argsort(item_ids, kind="stable")
        item_ids = item_ids[order]
        if (item_ids[1:] == item_ids[:-1]).any():
            raise ValueError("Item IDs must be unique")

        dimension = vectors.shape[1]
        if config.algorithm == "flat":
            native = faiss.IndexFlatIP(dimension)
        else:
            native = faiss.IndexHNSWFlat(
                dimension, config.hnsw_m, faiss.METRIC_INNER_PRODUCT
            )
            native.hnsw.efConstruction = config.ef_construction
        if len(item_ids):
            native.add(vectors[order])
        return cls(native, item_ids, config, source_sha256)

    def search(
        self,
        queries: ArrayLike,
        k: int,
        *,
        allowed_item_ids: ArrayLike | None = None,
        ef_search: int | None = None,
    ) -> SearchResult:
        """Search a query batch sharing the same optional raw-ID allow-list."""
        if type(k) is not int or k < 0:
            raise ValueError("k must be a nonnegative integer")
        effort = self.config.ef_search if ef_search is None else ef_search
        if type(effort) is not int or not 0 < effort < 2**31:
            raise ValueError("ef_search must be a positive 32-bit integer")
        if ef_search is not None and self.config.algorithm != "hnsw":
            raise ValueError("ef_search applies only to HNSW")
        vectors = _vectors(queries, self.config.similarity, self.dimension)
        positions = None
        if allowed_item_ids is not None:
            allowed = np.unique(_raw_ids(allowed_item_ids))
            located = np.searchsorted(self._item_ids, allowed)
            in_range = located < len(self)
            positions = located[in_range]
            positions = positions[self._item_ids[positions] == allowed[in_range]]
        eligible_count = len(self) if positions is None else len(positions)
        width = min(k, eligible_count)
        if not len(vectors) or not width:
            shape = (len(vectors), width)
            return SearchResult(
                np.empty(shape, dtype=np.int64), np.empty(shape, dtype=np.float32)
            )

        selector = None
        if positions is not None and len(positions) < len(self):
            selector = (
                faiss.IDSelectorArray(positions)
                if self.config.algorithm == "flat"
                else faiss.IDSelectorBatch(positions)
            )
        if self.config.algorithm == "hnsw":
            params = faiss.SearchParametersHNSW(efSearch=effort, sel=selector)
        elif selector is not None:
            params = faiss.SearchParameters(sel=selector)
        else:
            params = None
        scores, found = self._native.search(vectors, width, params=params)
        missing = found < 0
        ids = self._item_ids[found.clip(min=0)]
        ids[missing] = -1
        scores[missing] = -np.inf
        return SearchResult(ids, scores)

    def save(self, output: Path) -> None:
        if output.exists():
            raise FileExistsError(f"Index output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".faiss-", dir=output.parent) as temporary:
            stage = Path(temporary) / "bundle"
            stage.mkdir()
            faiss.write_index(self._native, str(stage / _INDEX))
            np.save(stage / _IDS, self._item_ids, allow_pickle=False)
            manifest = {
                "format_version": 1,
                "config": asdict(self.config),
                "rows": len(self),
                "dimension": self.dimension,
                "faiss_version": faiss.__version__,
                "source_embeddings_sha256": self.source_sha256,
                "sha256": {name: _sha256(stage / name) for name in (_INDEX, _IDS)},
            }
            (stage / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            stage.rename(output)

    @classmethod
    def load(cls, directory: Path) -> Self:
        """Load a locally produced bundle and check its payloads and index layout."""
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("format_version") != 1:
            raise ValueError("Unsupported FAISS bundle version")
        try:
            config = IndexConfig(**manifest["config"])
            for name in (_INDEX, _IDS):
                if _sha256(directory / name) != manifest["sha256"][name]:
                    raise ValueError(f"FAISS bundle checksum mismatch: {name}")
            rows, dimension = manifest["rows"], manifest["dimension"]
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid FAISS bundle manifest") from exc
        item_ids = _raw_ids(np.load(directory / _IDS, allow_pickle=False))
        if len(item_ids) != rows or (item_ids[1:] <= item_ids[:-1]).any():
            raise ValueError("Invalid item ID map in FAISS bundle")
        native = faiss.read_index(str(directory / _INDEX))
        expected = (
            faiss.IndexFlatIP if config.algorithm == "flat" else faiss.IndexHNSWFlat
        )
        if (
            not isinstance(native, expected)
            or native.ntotal != rows
            or native.d != dimension
            or native.metric_type != faiss.METRIC_INNER_PRODUCT
        ):
            raise ValueError("FAISS index does not match its manifest")
        return cls(native, item_ids, config, manifest.get("source_embeddings_sha256"))
