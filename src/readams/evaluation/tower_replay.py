"""Verified CPU replay of a frozen two-tower checkpoint."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from readams.retrieval.baselines import ItemIds
from readams.retrieval.tower_data import TowerData
from readams.retrieval.two_tower import item_embeddings

from .baselines import ValidationSnapshot, _sha256, load_snapshot
from .two_tower import LoadedTower, _user_tensors, load_tower_checkpoint


@dataclass(frozen=True)
class TowerReplay:
    loaded: LoadedTower
    snapshot: ValidationSnapshot
    data: TowerData

    def verify_items(self, ids: ItemIds, vectors: np.ndarray, similarity: str) -> None:
        trained = np.flatnonzero(self.loaded.trained_items)
        if (
            not np.array_equal(self.loaded.raw_items[trained - 1], ids)
            or similarity != self.loaded.model.config.similarity
        ):
            raise ValueError(
                "The item export does not match the checkpoint IDs and metric"
            )
        regenerated = item_embeddings(
            self.loaded.model, torch.from_numpy(trained), 128
        ).numpy()
        if regenerated.shape != vectors.shape or not np.allclose(
            regenerated, vectors, rtol=1e-5, atol=3e-7
        ):
            raise ValueError("Exported item vectors do not match the checkpoint")

    @torch.inference_mode()
    def encode(self, encoded_users: ItemIds, times: ItemIds) -> NDArray[np.float32]:
        model = self.loaded.model
        inputs = self.data.user_inputs(encoded_users, times, model.config.history_size)
        return model.encode_users(*_user_tensors(inputs, torch.device("cpu"))).numpy()


def load_tower_replay(
    bundle: Path, tower_run: Path, *, with_validation: bool = True
) -> TowerReplay:
    run = json.loads((tower_run / "report.json").read_text(encoding="utf-8"))
    if not isinstance(run, dict) or run.get("format_version") != 1:
        raise ValueError("Expected an M4 two-tower report")
    lag = run.get("label_lag_minutes")
    if type(lag) is not int or lag < 0 or type(run.get("best_epoch")) is not int:
        raise ValueError("Two-tower report is missing its label lag or selected epoch")
    loaded = load_tower_checkpoint(tower_run / "best.pt")
    snapshot = load_snapshot(
        bundle, lag, with_history=True, with_validation=with_validation
    )
    catalogue = bundle / "catalogue_upload_dates.csv.gz"
    hashes = {**snapshot.inputs_sha256, catalogue.name: _sha256(catalogue)}
    if loaded.inputs_sha256 != hashes or loaded.epoch != run["best_epoch"]:
        raise ValueError(
            "Prepared data or checkpoint does not match the selected two-tower run"
        )
    data = TowerData(snapshot.training, catalogue)
    if not np.array_equal(loaded.raw_users, data.users) or not np.array_equal(
        loaded.raw_items, data.items
    ):
        raise ValueError("Checkpoint ID maps do not match the prepared data")
    return TowerReplay(loaded, snapshot, data)
