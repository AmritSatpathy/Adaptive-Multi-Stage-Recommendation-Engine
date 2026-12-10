"""Paired study windows and disjoint seeded workload trials."""

from dataclasses import dataclass
from hashlib import sha256
from json import dumps

import numpy as np
import pandas as pd

from readams.ranking.examples import WINDOW, resolved_windows
from readams.retrieval.baselines import ItemIds


@dataclass(frozen=True)
class StudyQuery:
    seed: int
    time_ms: int
    user_id: int
    tab: int
    relevant: set[int]
    logged_negatives: set[int]
    observed_items: set[int]
    observed_positives: int

    @property
    def index_cohort(self) -> str:
        return (
            "all_positives_indexed"
            if self.observed_positives == len(self.relevant)
            else "some_positives_outside_index"
        )

    @property
    def logged_candidates(self) -> ItemIds:
        return np.array(sorted(self.relevant | self.logged_negatives), dtype=np.int64)

    def sampled_candidates(self, catalogue: ItemIds, size: int) -> ItemIds:
        """Keep known positives and draw distinct unobserved alternatives."""
        pool = catalogue[~np.isin(catalogue, sorted(self.observed_items))]
        rng = np.random.default_rng([self.seed, self.user_id, self.time_ms, self.tab])
        draws = rng.choice(pool, size=min(size, len(pool)), replace=False)
        return np.sort(np.r_[draws, np.array(sorted(self.relevant), dtype=np.int64)])


def study_queries(
    rows: pd.DataFrame,
    catalogue: ItemIds,
    lower: int,
    upper: int,
    seeds: tuple[int, ...],
    samples: int,
) -> tuple[list[StudyQuery], dict[str, object]]:
    support, audit = resolved_windows(rows, lower, upper)
    support = support[[*WINDOW, "video_id", "label"]].copy()
    support["indexed"] = support["video_id"].isin(catalogue)
    positives = support.loc[support["label"].eq(1)]
    counts = positives.groupby(WINDOW, sort=False)["indexed"].agg(["size", "sum"])
    pool = counts.loc[counts["sum"].gt(0)].reset_index()
    if len(pool) < len(seeds):
        raise ValueError(
            "Each seed needs at least one distinct window with an indexed positive"
        )
    # Divide available support fairly when a small prepared fixture cannot fill every trial.
    per_trial = min(samples, len(pool) // len(seeds))
    remaining = np.arange(len(pool))
    trials = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        picked = rng.choice(remaining, size=per_trial, replace=False)
        remaining = remaining[~np.isin(remaining, picked)]
        selected = pool.iloc[picked].assign(seed=seed)
        joined = selected.merge(support, on=WINDOW, how="inner")
        for (time_ms, user, tab), window in joined.groupby(WINDOW, sort=False):
            indexed = window.loc[window["indexed"]]
            trials.append(
                StudyQuery(
                    seed,
                    int(time_ms),
                    int(user),
                    int(tab),
                    set(indexed.loc[indexed["label"].eq(1), "video_id"]),
                    set(indexed.loc[indexed["label"].eq(0), "video_id"]),
                    set(window["video_id"]),
                    int(window["size"].iat[0]),
                )
            )
    digest_rows = [
        (
            q.seed,
            q.time_ms,
            q.user_id,
            q.tab,
            sorted(q.relevant),
            sorted(q.logged_negatives),
            sorted(q.observed_items),
            q.observed_positives,
        )
        for q in trials
    ]
    return trials, {
        **audit,
        "resolved_windows": len(support[WINDOW].drop_duplicates()),
        "observed_positive_windows": len(counts),
        "windows_with_indexed_positive": len(pool),
        "positive_windows_outside_index": len(counts) - len(pool),
        "indexed_positives": int(positives["indexed"].sum()),
        "observed_positives": len(positives),
        "sampled_windows": len(trials),
        "sampled_users": len({q.user_id for q in trials}),
        "sampled_indexed_positives": sum(len(q.relevant) for q in trials),
        "sampled_observed_positives": sum(q.observed_positives for q in trials),
        "sha256": sha256(
            dumps(digest_rows, separators=(",", ":")).encode()
        ).hexdigest(),
    }
