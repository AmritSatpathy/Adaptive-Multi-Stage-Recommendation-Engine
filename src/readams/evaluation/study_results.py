"""Query-level study measurements and aggregation."""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain

import numpy as np
from numpy.typing import NDArray

from readams.policy.cascade import CascadeTrace
from readams.reranking.mmr import unit_vectors
from readams.retrieval.baselines import ItemIds
from readams.retrieval.faiss_index import ItemVectors

from .offline_metrics import (
    ListQuality,
    list_quality,
    paired_p95_interval,
    paired_user_interval,
)
from .study_samples import StudyQuery


@dataclass(frozen=True)
class StudyRow:
    query: StudyQuery
    history: str
    ids: ItemIds
    quality: ListQuality
    diversity: float | None
    novelty: float | None
    candidates: ItemIds | None
    trace: CascadeTrace | None


class SlateMeasures:
    def __init__(
        self, items: ItemVectors, novelty_bits: NDArray[np.float64], k: int
    ) -> None:
        self.catalogue = items.item_ids
        self.vectors = unit_vectors(items.embeddings)
        self.bits = novelty_bits
        self.k = k

    def measure(
        self,
        query: StudyQuery,
        history: str,
        ids: ItemIds,
        candidates: ItemIds | None = None,
        trace: CascadeTrace | None = None,
    ) -> StudyRow:
        quality = list_quality(ids, query.relevant, self.k)
        positions = np.searchsorted(self.catalogue, ids)
        if (positions >= len(self.catalogue)).any() or not np.array_equal(
            self.catalogue[positions], ids
        ):
            raise ValueError("A study result contains an item outside the frozen index")
        if candidates is not None and not np.isin(ids, candidates).all():
            raise ValueError(
                "A study result contains an item outside the matched candidate set"
            )
        diversity = None
        if len(ids) > 1:
            units = self.vectors[positions]
            pairs = (units @ units.T)[np.triu_indices(len(ids), 1)]
            diversity = float(((1 - np.clip(pairs, -1, 1)) / 2).mean())
        novelty = float(self.bits[positions].mean()) if len(ids) else None
        return StudyRow(
            query, history, ids, quality, diversity, novelty, candidates, trace
        )


def _mean(values: Iterable[float | None]) -> float | None:
    available = [value for value in values if value is not None]
    return float(np.mean(available)) if available else None


def aggregate(rows: list[StudyRow], catalogue_size: int) -> dict[str, object]:
    distinct = len(set(chain.from_iterable(r.ids for r in rows)))
    eligible = catalogue_size
    if rows and rows[0].candidates is not None:
        eligible = len(set(chain.from_iterable(r.candidates for r in rows)))
    quality = {
        field: _mean(getattr(row.quality, field) for row in rows)
        for field in ListQuality._fields
    }
    result = {
        "queries": len(rows),
        "users": len({row.query.user_id for row in rows}),
        "eligible_positives": sum(len(row.query.relevant) for row in rows),
        "observed_positives": sum(row.query.observed_positives for row in rows),
        "quality_at_10": quality,
        "distinct_returned_items": distinct,
        "eligible_item_union": eligible if rows else 0,
        "mean_candidates_available": _mean(
            catalogue_size if row.candidates is None else len(row.candidates)
            for row in rows
        ),
        "coverage": distinct / eligible if rows and eligible else None,
        "mean_returned": _mean(len(row.ids) for row in rows),
        "intra_list_diversity": _mean(row.diversity for row in rows),
        "lists_with_pairs": sum(row.diversity is not None for row in rows),
        "novelty_bits": _mean(row.novelty for row in rows),
    }
    times = [row.trace.total_ms for row in rows if row.trace is not None]
    if times:
        result["latency_ms"] = dict(
            zip(
                ("p50", "p95", "p99"),
                np.percentile(times, [50, 95, 99]).tolist(),
                strict=True,
            )
        )
        result["actual_miss_rate"] = _mean(
            row.trace.actual_miss for row in rows if row.trace is not None
        )
    return result


def cohorts(rows: list[StudyRow]) -> dict[str, list[StudyRow]]:
    filters = {
        "cold_user": lambda row: row.history == "cold_user",
        "warm_1_to_4": lambda row: row.history == "warm_1_to_4",
        "warm_5_plus": lambda row: row.history == "warm_5_plus",
        "all_positives_indexed": lambda row: (
            row.query.index_cohort == "all_positives_indexed"
        ),
        "some_positives_outside_index": lambda row: (
            row.query.index_cohort == "some_positives_outside_index"
        ),
    }
    return {
        name: [row for row in rows if matches(row)] for name, matches in filters.items()
    }


def summarize(
    rows: list[StudyRow], catalogue_size: int, seeds: tuple[int, ...]
) -> dict[str, object]:
    return {
        "all": aggregate(rows, catalogue_size),
        "by_seed": {
            str(seed): aggregate(
                [row for row in rows if row.query.seed == seed], catalogue_size
            )
            for seed in seeds
        },
        "cohorts": {
            name: aggregate(group, catalogue_size)
            for name, group in cohorts(rows).items()
        },
    }


def paired_difference(
    left: list[StudyRow], right: list[StudyRow], draws: int
) -> dict[str, object]:
    if len(left) != len(right) or any(
        a.query != b.query for a, b in zip(left, right, strict=True)
    ):
        raise ValueError("Paired results must share ordered queries and relevance")
    rng = np.random.default_rng(9309)
    users = np.array([row.query.user_id for row in left], dtype=np.int64)
    result = {"queries": len(left), "users": len(np.unique(users))}
    for field in ("ndcg", "recall"):
        values = np.array(
            [getattr(row.quality, field) for row in left], dtype=np.float64
        )
        baseline = np.array(
            [getattr(row.quality, field) for row in right], dtype=np.float64
        )
        result[field] = {
            "delta": _mean(values - baseline),
            "interval_95": paired_user_interval(users, values, baseline, draws, rng),
        }
    if left and left[0].trace is not None and right[0].trace is not None:
        values = np.array([row.trace.total_ms for row in left], dtype=np.float64)
        baseline = np.array([row.trace.total_ms for row in right], dtype=np.float64)
        trials = np.array([row.query.seed for row in left], dtype=np.uint64)
        result["p95_latency_ms"] = {
            "delta": float(np.percentile(values, 95) - np.percentile(baseline, 95)),
            "interval_95": paired_p95_interval(trials, values, baseline, draws, rng),
        }
    return result


def compare(
    left: list[StudyRow], right: list[StudyRow], draws: int
) -> dict[str, object]:
    left_cohorts, right_cohorts = cohorts(left), cohorts(right)
    return {
        "all": paired_difference(left, right, draws),
        "cohorts": {
            name: paired_difference(rows, right_cohorts[name], draws)
            for name, rows in left_cohorts.items()
        },
    }
