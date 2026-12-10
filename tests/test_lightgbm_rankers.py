from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from readams.ranking.examples import FEATURES

pytest.importorskip("lightgbm", reason="Install the ranking extra")
from readams.ranking.lightgbm_rankers import ClickRankers, RankerConfig, fit_rankers


def _examples() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = pd.DataFrame(
        {"group": np.repeat(np.arange(40), 2), "label": np.tile([0, 1], 40)}
    )
    features = pd.DataFrame(0.0, index=rows.index, columns=list(FEATURES))
    features["tab"] = 1
    features["retrieval_score"] = 1 - rows["label"]
    return rows, features


def test_rankers_learn_matched_binary_groups_and_reload_scores(tmp_path: Path):
    rows, features = _examples()
    config = RankerConfig(rounds=10, min_data_in_leaf=2)
    models = fit_rankers(rows, features, config, max_k=3)
    scores = models.predict(features, threads=1)
    assert np.all((scores["pointwise"] > 0) & (scores["pointwise"] < 1))
    for name in ("pointwise", "lambdamart"):
        assert (scores[name][1::2] > scores[name][::2]).all()
    models.save(tmp_path)
    replay = ClickRankers.load(tmp_path).predict(features, threads=1)
    for name in scores:
        np.testing.assert_array_equal(scores[name], replay[name])


def test_fit_rejects_homogeneous_groups_and_misaligned_labels():
    rows, features = _examples()
    with pytest.raises(ValueError, match="share row and column order"):
        fit_rankers(rows, features.iloc[::-1], RankerConfig(), 10)
    changed = rows.assign(label=0)
    with pytest.raises(ValueError, match="both positive and observed zero"):
        fit_rankers(changed, features, RankerConfig(), 10)
    with pytest.raises(ValueError, match="observed binary outcomes"):
        fit_rankers(rows.assign(label=0.5), features, RankerConfig(), 10)
    ordering = np.roll(np.arange(len(rows)), 1)
    with pytest.raises(ValueError, match="contiguous and sorted"):
        fit_rankers(rows.iloc[ordering], features.iloc[ordering], RankerConfig(), 10)
