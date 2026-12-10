"""Train and reload comparable pointwise and pairwise LightGBM rankers."""

from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .examples import FEATURES


@dataclass(frozen=True)
class RankerConfig:
    rounds: int = 80
    num_leaves: int = 15
    min_data_in_leaf: int = 8
    learning_rate: float = 0.05
    seed: int = 42
    threads: int = 1

    def __post_init__(self) -> None:
        for value in (self.rounds, self.min_data_in_leaf, self.threads):
            if type(value) is not int or value <= 0:
                raise ValueError(
                    "Rounds, leaf size and threads must be positive integers"
                )
        if type(self.num_leaves) is not int or not 2 <= self.num_leaves <= 131_072:
            raise ValueError("num_leaves must be between 2 and 131072")
        if type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError(
                "LightGBM seed must be a nonnegative 32-bit signed integer"
            )
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Ranking learning rate must be finite and positive")


@dataclass(frozen=True)
class ClickRankers:
    pointwise: lgb.Booster
    lambdamart: lgb.Booster

    def save(self, directory: Path) -> None:
        self.pointwise.save_model(str(directory / "pointwise.txt"))
        self.lambdamart.save_model(str(directory / "lambdamart.txt"))

    @classmethod
    def load(cls, directory: Path) -> "ClickRankers":
        return cls(
            lgb.Booster(model_file=str(directory / "pointwise.txt")),
            lgb.Booster(model_file=str(directory / "lambdamart.txt")),
        )

    def predict(
        self, features: pd.DataFrame, threads: int
    ) -> dict[str, NDArray[np.float64]]:
        return {
            name: np.asarray(
                model.predict(features, validate_features=True, num_threads=threads)
            )
            if len(features)
            else np.empty(0, dtype=np.float64)
            for name, model in (
                ("pointwise", self.pointwise),
                ("lambdamart", self.lambdamart),
            )
        }


def fit_rankers(
    rows: pd.DataFrame, features: pd.DataFrame, config: RankerConfig, max_k: int
) -> ClickRankers:
    """Fit the two objectives on identical contiguous groups of observed labels."""
    if not len(rows):
        raise ValueError(
            "Ranking fit requires windows with both positive and zero outcomes"
        )
    if not rows.index.equals(features.index) or tuple(features.columns) != FEATURES:
        raise ValueError("Ranking features and labels must share row and column order")
    group = rows["group"].to_numpy(dtype=np.int64)
    if (np.diff(group) < 0).any():
        raise ValueError("Ranking group rows must be contiguous and sorted")
    if not rows["label"].isin((0, 1)).all():
        raise ValueError("Ranker labels must be observed binary outcomes")
    labels = rows["label"].to_numpy(dtype=np.int64)
    _, sizes = np.unique(group, return_counts=True)
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    counts = np.add.reduceat(labels, starts)
    if ((counts == 0) | (counts == sizes)).any():
        raise ValueError(
            "Each fit group must contain both positive and observed zero outcomes"
        )
    parameters = {
        "learning_rate": config.learning_rate,
        "num_leaves": config.num_leaves,
        "min_data_in_leaf": config.min_data_in_leaf,
        "num_threads": config.threads,
        "seed": config.seed,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
        "metric": "None",
    }
    pointwise = lgb.train(
        {**parameters, "objective": "binary"},
        lgb.Dataset(features, label=labels, categorical_feature=["tab"]),
        num_boost_round=config.rounds,
    )
    lambdamart = lgb.train(
        {
            **parameters,
            "objective": "lambdarank",
            "label_gain": [0, 1],
            "lambdarank_truncation_level": max_k + 3,
        },
        lgb.Dataset(features, label=labels, group=sizes, categorical_feature=["tab"]),
        num_boost_round=config.rounds,
    )
    return ClickRankers(pointwise, lambdamart)
