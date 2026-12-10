"""Compare bounded MMR and popularity-aware re-ranking on the M6 validation replay."""

import json
from dataclasses import asdict, dataclass, field
from math import isclose
from os import link
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from readams.data.schema import EXPOSURE_KEYS
from readams.ranking.examples import RankingExamples, RankingFeatures
from readams.ranking.lightgbm_rankers import ClickRankers
from readams.reranking.mmr import exposure_novelty, rerank_positions, unit_vectors
from readams.retrieval.baselines import ItemIds
from readams.retrieval.faiss_index import ItemVectors

from .baselines import _sha256
from .metrics import binary_rank_metrics
from .ranking import (
    load_ranking_replay,
    mixed_groups,
    ranking_threads,
    read_ranking_report,
    score_order,
)

RankerName = Literal["pointwise", "lambdamart"]


@dataclass(frozen=True)
class RerankingConfig:
    ranker: RankerName = "pointwise"
    limit: int = 50
    relevance_weights: tuple[float, ...] = (0.25, 0.5, 0.75, 0.9)
    novelty_weight: float = 0.2

    def __post_init__(self) -> None:
        if self.ranker not in ("pointwise", "lambdamart"):
            raise ValueError(
                "Re-ranking requires a saved pointwise or LambdaMART model"
            )
        if type(self.limit) is not int or self.limit <= 0:
            raise ValueError("Re-ranking prefix limit must be a positive integer")
        if (
            not self.relevance_weights
            or len(set(self.relevance_weights)) != len(self.relevance_weights)
            or any(not 0 <= weight < 1 for weight in self.relevance_weights)
        ):
            raise ValueError("MMR needs distinct relevance weights in [0, 1)")
        if not 0 <= self.novelty_weight <= 1:
            raise ValueError("Novelty weight must be in [0, 1]")

    def arms(self) -> dict[str, tuple[float, float]]:
        weights = {
            "ranked": (1.0, 0.0),
            **{f"mmr_{weight}": (weight, 0.0) for weight in self.relevance_weights},
        }
        if self.novelty_weight:
            weights["novelty_only"] = (1.0, self.novelty_weight)
            weights.update(
                {
                    f"mmr_{weight}_novelty": (weight, self.novelty_weight)
                    for weight in self.relevance_weights
                }
            )
        return weights


@dataclass
class _ListMeasures:
    recall: list[float] = field(default_factory=list)
    ndcg: list[float] = field(default_factory=list)
    diversity: list[float] = field(default_factory=list)
    novelty: list[float] = field(default_factory=list)
    sizes: list[int] = field(default_factory=list)
    distinct: set[int] = field(default_factory=set)
    changed: int = 0

    def add(
        self,
        ids: ItemIds,
        relevant: set[int],
        k: int,
        vectors: NDArray[np.float64],
        bits: NDArray[np.float64],
        baseline: ItemIds,
    ) -> None:
        recall, ndcg = binary_rank_metrics(ids, relevant, k)
        self.recall.append(recall)
        self.ndcg.append(ndcg)
        if len(ids) >= 2:
            pair = np.triu_indices(len(ids), k=1)
            cosine = np.clip((vectors @ vectors.T)[pair], -1, 1)
            self.diversity.append(float(np.mean((1 - cosine) / 2)))
        self.novelty.append(float(bits.mean()))
        self.sizes.append(len(ids))
        self.distinct.update(ids.tolist())
        self.changed += not np.array_equal(ids, baseline)

    def report(self, catalogue_size: int) -> dict[str, int | float | None]:
        return {
            "recall": float(np.mean(self.recall)) if self.recall else None,
            "ndcg": float(np.mean(self.ndcg)) if self.ndcg else None,
            "intra_list_diversity": float(np.mean(self.diversity))
            if self.diversity
            else None,
            "lists_with_pairs": len(self.diversity),
            "novelty_bits": float(np.mean(self.novelty)) if self.novelty else None,
            "mean_returned": float(np.mean(self.sizes)) if self.sizes else None,
            "distinct_items": len(self.distinct),
            "catalogue_coverage": len(self.distinct) / catalogue_size
            if self.sizes
            else None,
            "changed_order_fraction": self.changed / len(self.sizes)
            if self.sizes
            else None,
        }


def evaluate_reranking(
    examples: RankingExamples,
    scores: NDArray[np.float64],
    items: ItemVectors,
    bits: NDArray[np.float64],
    ks: tuple[int, ...],
    config: RerankingConfig,
) -> dict[str, dict[str, dict[str, int | float | None]]]:
    """Measure every arm on the same mixed windows and ranked-list cutoffs."""
    rows = examples.rows
    ids = rows["video_id"].to_numpy(dtype=np.int64)
    upstream = rows["retrieval_rank"].to_numpy(dtype=np.int64)
    labels = rows["label"].to_numpy(dtype=np.int64)
    if scores.shape != ids.shape or not np.isfinite(scores).all():
        raise ValueError("Expected aligned finite scores from the frozen ranker")
    catalogue_ids = items.item_ids
    indices = np.searchsorted(catalogue_ids, ids)
    if (indices >= len(catalogue_ids)).any() or not np.array_equal(
        catalogue_ids[indices], ids
    ):
        raise ValueError("Every re-ranking item must belong to the frozen index")
    vectors = unit_vectors(items.embeddings)
    span = float(np.ptp(bits))
    novelty = (bits - bits.min()) / span if span else np.zeros_like(bits)
    arms = config.arms()
    measures = {arm: {k: _ListMeasures() for k in ks} for arm in arms}
    max_k = max(ks)
    for group in mixed_groups(rows):
        relevant = set(ids[group][labels[group] == 1])
        order = group[score_order(ids[group], upstream[group], scores[group])]
        ranked_ids = ids[order]
        locations = indices[order]
        baseline = ranked_ids[:max_k]
        for arm, (relevance_weight, novelty_weight) in arms.items():
            chosen = (
                np.arange(len(baseline))
                if arm == "ranked"
                else rerank_positions(
                    ranked_ids,
                    scores[order],
                    items.embeddings[locations],
                    k=max_k,
                    limit=config.limit,
                    relevance_weight=relevance_weight,
                    novelty=novelty[locations] if novelty_weight else None,
                    novelty_weight=novelty_weight,
                )
            )
            returned = ranked_ids[chosen]
            returned_locations = locations[chosen]
            for k in ks:
                selected = returned_locations[:k]
                measures[arm][k].add(
                    returned[:k],
                    relevant,
                    k,
                    vectors[selected],
                    bits[selected],
                    baseline[:k],
                )
    return {
        arm: {
            f"at_{k}": measure.report(len(catalogue_ids)) for k, measure in cuts.items()
        }
        for arm, cuts in measures.items()
    }


def run_reranking(
    bundle: Path,
    early_bundle: Path,
    tower_run: Path,
    index: Path,
    ranking_run: Path,
    output: Path,
    config: RerankingConfig,
) -> None:
    if output.exists():
        raise FileExistsError(f"Re-ranking output already exists: {output}")
    source_path = ranking_run / "report.json"
    protocol, threads, source = read_ranking_report(source_path)
    recorded = source.get("validation", {})
    if max(protocol.ks) > config.limit:
        raise ValueError(
            "The re-ranking prefix limit must include the largest M6 cutoff"
        )

    with ranking_threads(threads):
        replay = load_ranking_replay(bundle, early_bundle, tower_run, index, protocol)
        replay.verify_source(source)
        train = replay.data.training
        assert train.history is not None
        counts = (
            train.history.exposures.drop_duplicates(EXPOSURE_KEYS)["video_id"]
            .value_counts()
            .reindex(replay.items.item_ids, fill_value=0)
            .to_numpy(dtype=np.int64)
        )
        bits = exposure_novelty(counts)
        features = RankingFeatures(train, replay.catalogue)
        models = ClickRankers.load(ranking_run)

        validation = {}
        for regime, examples in replay.validation_examples():
            try:
                previous = recorded[regime]
                expected = previous["ranking_metrics_mixed_windows"][config.ranker]
                if examples.audit != previous["support"]:
                    raise ValueError(f"Replayed support differs from M6 for {regime}")
                expected_metrics = {
                    (k, metric): expected[f"{metric}_at_{k}"]
                    for k in protocol.ks
                    for metric in ("recall", "ndcg")
                }
            except (KeyError, TypeError) as exc:
                raise ValueError(
                    f"M6 report is missing metrics or support for {regime}"
                ) from exc

            scores = models.predict(features.transform(examples.rows), threads)[
                config.ranker
            ]
            measured = evaluate_reranking(
                examples, scores, replay.items, bits, protocol.ks, config
            )
            for (k, metric), prior in expected_metrics.items():
                current = measured["ranked"][f"at_{k}"][metric]
                if current != prior and (
                    current is None
                    or prior is None
                    or not isclose(current, prior, rel_tol=0, abs_tol=1e-12)
                ):
                    raise ValueError(
                        f"Replayed baseline {metric}@{k} differs from M6 for {regime}"
                    )
            validation[regime] = {"support": examples.audit, "arms": measured}

    report = {
        "format_version": 1,
        "protocol": "mmr_on_m6_mixed_exposure_windows",
        "ranking_config": asdict(protocol),
        "reranking_config": asdict(config),
        "arms": {
            name: {"relevance_weight": relevance, "novelty_weight": novelty}
            for name, (relevance, novelty) in config.arms().items()
        },
        "target": replay.data.target,
        "cutoffs_ms": replay.cutoffs_ms,
        "inputs_sha256": {
            **replay.inputs_sha256,
            "ranking_report": _sha256(source_path),
            "ranker_model": _sha256(ranking_run / f"{config.ranker}.txt"),
        },
        "catalogue_items": len(replay.items.item_ids),
        "catalogue_prior_exposures": int(counts.sum()),
        "validation": validation,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".reranking-", dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        staged.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        link(staged, output)
