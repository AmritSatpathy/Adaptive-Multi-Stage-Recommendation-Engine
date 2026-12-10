"""Train, select, reload and evaluate two-tower retrieval on the shared protocol."""

import json
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import Tensor

from readams.retrieval.baselines import (
    ItemIds,
    Popularity,
    Request,
    TrainingData,
    _rank,
)
from readams.retrieval.pair_sampling import PairSampler
from readams.retrieval.tower_data import TowerData, UserInputs
from readams.retrieval.two_tower import (
    TowerConfig,
    TwoTower,
    item_embeddings,
    retrieval_loss,
)

from .baselines import ValidationSnapshot, _sha256, load_snapshot

BOOLS = NDArray[np.bool_]
_CATALOGUE = "catalogue_upload_dates.csv.gz"


def _tensor(array: np.ndarray, device: torch.device) -> Tensor:
    return torch.from_numpy(array).to(device)


def _user_tensors(
    inputs: UserInputs, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    return (
        _tensor(inputs.ids, device),
        _tensor(inputs.histories, device),
        _tensor(inputs.numeric, device),
    )


class TowerRanker:
    """Rank the same candidate IDs as the other models, with a popularity fallback."""

    def __init__(
        self,
        model: TwoTower,
        data: TowerData,
        training: TrainingData,
        trained_users: BOOLS,
        trained_items: BOOLS,
    ) -> None:
        self.model = model.eval()
        self.data = data
        self.device = model.user_embedding.weight.device
        self.trained_users = trained_users
        self.trained_items = trained_items
        self.popularity = Popularity().fit(training)
        encoded = torch.arange(len(trained_items), device=self.device)
        self.vectors = item_embeddings(model, encoded, model.config.batch_size)

    def recommend(self, request: Request, candidates: ItemIds, k: int) -> ItemIds:
        return self.recommend_batch(
            np.array([request.user_id], dtype=np.int64),
            candidates,
            k,
            time_ms=request.time_ms,
        )[0]

    @torch.inference_mode()
    def recommend_batch(
        self, users: ItemIds, candidates: ItemIds, k: int, *, time_ms: int | None = None
    ) -> list[ItemIds]:
        if time_ms is None:
            raise ValueError("Two-tower ranking requires a request timestamp")
        fallback = self.popularity.recommend(Request(0, time_ms), candidates, k)
        rankings = [fallback] * len(users)
        user_ids = self.data.encode_users(users)
        item_ids = self.data.encode_items(candidates)
        warm = np.flatnonzero(self.trained_users[user_ids])
        known = self.trained_items[item_ids]
        if k <= 0 or not known.any() or not len(warm):
            return rankings
        learned = candidates[known]
        tail = self.popularity.recommend(
            Request(0, time_ms), candidates[~known], max(0, k - len(learned))
        )
        inputs = self.data.user_inputs(
            user_ids[warm],
            np.full(len(warm), time_ms, dtype=np.int64),
            self.model.config.history_size,
        )
        queries = self.model.encode_users(*_user_tensors(inputs, self.device))
        items = self.vectors[_tensor(item_ids[known], self.device)]
        scores = (queries @ items.T).cpu().numpy().astype(np.float64)
        for row, score in zip(warm, scores, strict=True):
            top = _rank(learned, score, k)
            rankings[row] = np.concatenate((top, tail)) if len(tail) else top
        return rankings

    def export_items(self, path: Path) -> int:
        indices = np.flatnonzero(self.trained_items)
        np.savez(
            path,
            item_ids=self.data.items.take(indices - 1).to_numpy(dtype=np.int64),
            embeddings=self.vectors[_tensor(indices, self.device)].cpu().numpy(),
            similarity=self.model.config.similarity,
        )
        return len(indices)


@dataclass(frozen=True)
class LoadedTower:
    model: TwoTower
    epoch: int
    raw_users: ItemIds
    raw_items: ItemIds
    trained_users: BOOLS
    trained_items: BOOLS
    inputs_sha256: dict[str, str]


def load_tower_checkpoint(path: Path, device: str = "cpu") -> LoadedTower:
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact.get("format_version") != 1:
        raise ValueError("Unsupported two-tower checkpoint version")
    config = TowerConfig(**artifact["config"])
    model = TwoTower(
        config, len(artifact["raw_users"]) + 1, artifact["model"]["item_features"]
    )
    model.load_state_dict(artifact["model"])
    return LoadedTower(
        model.to(device).eval(),
        artifact["epoch"],
        artifact["raw_users"].numpy(),
        artifact["raw_items"].numpy(),
        artifact["trained_users"].numpy(),
        artifact["trained_items"].numpy(),
        artifact["inputs_sha256"],
    )


def _train_epoch(
    model: TwoTower,
    data: TowerData,
    optimizer: torch.optim.Optimizer,
    order: ItemIds,
    sampled: ItemIds | None,
    trained_users: BOOLS,
    trained_items: BOOLS,
) -> tuple[float, int]:
    config = model.config
    device = model.user_embedding.weight.device
    loss_sum = 0.0
    trained_count = 0
    model.train()
    for start in range(0, len(order), config.batch_size):
        rows = order[start : start + config.batch_size]
        users, times = data.positive_users[rows], data.positive_times[rows]
        positives = data.positive_items[rows]
        if sampled is None:
            items = positives
            valid = data.in_batch_mask(users, positives, times)
            targets = np.arange(len(rows), dtype=np.int64)
        else:
            negatives = sampled[rows] + 1
            items = np.column_stack((positives, negatives))
            valid = items != 0
            targets = np.zeros(len(rows), dtype=np.int64)
        supported = valid.sum(axis=1) > 1
        count = int(supported.sum())
        if not count:
            continue
        inputs = data.user_inputs(users, times, config.history_size)
        optimizer.zero_grad(set_to_none=True)
        logits = model(*_user_tensors(inputs, device), _tensor(items, device))
        loss = retrieval_loss(
            logits / config.temperature,
            _tensor(valid, device),
            _tensor(targets, device),
            config.loss,
        )
        loss.backward()
        optimizer.step()
        trained_users[users[supported]] = True
        item_support = valid[supported]
        known_items = (
            items[item_support.any(axis=0)]
            if sampled is None
            else items[supported][item_support]
        )
        trained_items[known_items] = True
        loss_sum += loss.detach().item() * count
        trained_count += count
    if not trained_count or not np.isfinite(loss_sum):
        raise ValueError(
            "Training needs finite loss and positive anchors with eligible alternatives"
        )
    return loss_sum / trained_count, trained_count


def _fit(
    snapshot: ValidationSnapshot,
    data: TowerData,
    config: TowerConfig,
    device: torch.device,
    k: int,
    inputs: dict[str, str],
    checkpoint: Path,
) -> list[dict[str, float | int]]:
    torch.manual_seed(config.seed)
    shuffle_seed, sample_seed = np.random.SeedSequence(config.seed).spawn(2)
    shuffle_rng = np.random.default_rng(shuffle_seed)
    sample_rng = np.random.default_rng(sample_seed)
    sampler = (
        PairSampler(snapshot.training, "unobserved", config.sampler)
        if config.sampler != "in-batch"
        else None
    )
    model = TwoTower(
        config, len(data.users) + 1, torch.from_numpy(data.item_features)
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    users = np.zeros(len(data.users) + 1, dtype=bool)
    items = np.zeros(len(data.items) + 1, dtype=bool)
    history: list[dict[str, float | int]] = []
    best_ndcg, best_epoch = -1.0, 0
    for epoch in range(1, config.epochs + 1):
        order = shuffle_rng.permutation(len(data.anchors))
        sampled = sampler.draw_items(sample_rng) if sampler else None
        loss, trained_count = _train_epoch(
            model, data, optimizer, order, sampled, users, items
        )
        ranker = TowerRanker(model, data, snapshot.training, users, items)
        validation = snapshot.evaluate({"two_tower": ranker}, k, ("standard",))[
            "standard"
        ]
        ndcg = validation["overall"]["metrics"]["two_tower"]["ndcg_at_k"]
        if ndcg is None:
            raise ValueError(
                "Standard validation needs an eligible observed positive for early stopping"
            )
        history.append(
            {
                "epoch": epoch,
                "training_loss": loss,
                "supported_anchors": trained_count,
                "ndcg_at_k": ndcg,
            }
        )
        if ndcg > best_ndcg:
            best_ndcg, best_epoch = ndcg, epoch
            torch.save(
                {
                    "format_version": 1,
                    "epoch": epoch,
                    "config": asdict(config),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "raw_users": torch.from_numpy(
                        data.users.to_numpy(dtype=np.int64, copy=True)
                    ),
                    "raw_items": torch.from_numpy(
                        data.items.to_numpy(dtype=np.int64, copy=True)
                    ),
                    "trained_users": torch.from_numpy(users),
                    "trained_items": torch.from_numpy(items),
                    "inputs_sha256": inputs,
                },
                checkpoint,
            )
        elif epoch - best_epoch >= config.patience:
            break
    return history


def run_two_tower(
    bundle: Path,
    output: Path,
    config: TowerConfig,
    *,
    k: int = 10,
    label_lag_minutes: int = 60,
    device: str = "cpu",
    threads: int = 1,
) -> None:
    """Publish a best checkpoint, exported vectors and validation report together."""
    if k <= 0 or threads <= 0 or label_lag_minutes < 0:
        raise ValueError(
            "k and threads must be positive and label lag must be nonnegative"
        )
    if output.exists():
        raise FileExistsError(f"Two-tower output already exists: {output}")
    if device not in ("cpu", "cuda"):
        raise ValueError("Two-tower device must be cpu or cuda")
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise ValueError(
                "CUDA is unavailable. Check the PyTorch build and GPU driver."
            )
    compute = torch.device(device)
    snapshot = load_snapshot(bundle, label_lag_minutes, with_history=True)
    catalogue = bundle / _CATALOGUE
    data = TowerData(snapshot.training, catalogue)
    inputs = {**snapshot.inputs_sha256, _CATALOGUE: _sha256(catalogue)}
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".two-tower-", dir=output.parent) as temporary:
            staging = Path(temporary) / "bundle"
            staging.mkdir()
            checkpoint = staging / "best.pt"
            history = _fit(snapshot, data, config, compute, k, inputs, checkpoint)
            loaded = load_tower_checkpoint(checkpoint, device=device)
            if not (
                loaded.inputs_sha256 == inputs
                and np.array_equal(loaded.raw_users, data.users)
                and np.array_equal(loaded.raw_items, data.items)
            ):
                raise ValueError(
                    "Checkpoint training inputs differ from the evaluated bundle"
                )
            ranker = TowerRanker(
                loaded.model,
                data,
                snapshot.training,
                loaded.trained_users,
                loaded.trained_items,
            )
            exported = ranker.export_items(staging / "items.npz")
            validation = snapshot.evaluate({"two_tower": ranker}, k)
            report = {
                "format_version": 1,
                "protocol": "full_catalogue_user_day",
                "config": asdict(config),
                "k": k,
                "label_lag_minutes": label_lag_minutes,
                "device": device,
                "threads": threads,
                "cuda_peak_memory_bytes": torch.cuda.max_memory_allocated()
                if device == "cuda"
                else None,
                "inputs_sha256": inputs,
                "target": snapshot.target,
                "cutoffs_ms": snapshot.cutoffs_ms,
                "training": snapshot.training_audit,
                "software": {
                    "python": platform.python_version(),
                    "torch": str(torch.__version__),
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                },
                "best_epoch": loaded.epoch,
                "epochs": history,
                "exported_items": exported,
                "validation": validation,
            }
            (staging / "report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            staging.rename(output)
    finally:
        torch.use_deterministic_algorithms(
            previous_determinism, warn_only=previous_warn_only
        )
        torch.set_num_threads(previous_threads)
