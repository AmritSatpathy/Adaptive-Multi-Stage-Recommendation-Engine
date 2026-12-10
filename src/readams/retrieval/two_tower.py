"""PyTorch two-tower encoders and masked retrieval losses."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .tower_data import USER_FEATURES

Loss = Literal["softmax", "bpr"]


@dataclass(frozen=True)
class TowerConfig:
    embedding_dim: int = 32
    hidden_dim: int = 64
    history_size: int = 20
    pooling: Literal["mean", "none"] = "mean"
    similarity: Literal["cosine", "dot"] = "cosine"
    sampler: Literal["in-batch", "uniform", "popularity"] = "in-batch"
    loss: Loss = "softmax"
    temperature: float = 0.1
    learning_rate: float = 0.001
    batch_size: int = 128
    epochs: int = 3
    patience: int = 2
    seed: int = 42

    def __post_init__(self) -> None:
        sizes = (
            self.embedding_dim,
            self.hidden_dim,
            self.history_size,
            self.epochs,
            self.patience,
        )
        if any(type(value) is not int or value <= 0 for value in sizes):
            raise ValueError(
                "Tower sizes, epochs and patience must be positive integers"
            )
        if type(self.batch_size) is not int or self.batch_size < 2:
            raise ValueError("Tower batch size must be at least two")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("Tower seed must be a nonnegative 64-bit integer")
        if any(
            not isfinite(x) or x <= 0 for x in (self.temperature, self.learning_rate)
        ):
            raise ValueError(
                "Temperature and learning rate must be finite and positive"
            )
        if (
            self.pooling not in ("mean", "none")
            or self.similarity not in ("cosine", "dot")
            or self.sampler not in ("in-batch", "uniform", "popularity")
            or self.loss not in ("softmax", "bpr")
        ):
            raise ValueError("Unsupported pooling, similarity, sampler or loss")


def masked_mean(embeddings: Tensor, valid: Tensor) -> Tensor:
    mask = valid.unsqueeze(-1)
    return (embeddings * mask).sum(dim=-2) / mask.sum(dim=-2).clamp_min(1)


class TwoTower(nn.Module):
    def __init__(
        self, config: TowerConfig, user_count: int, item_features: Tensor
    ) -> None:
        super().__init__()
        self.config = config
        dim = config.embedding_dim
        self.user_embedding = nn.Embedding(user_count, dim, padding_idx=0)
        self.item_embedding = nn.Embedding(len(item_features), dim, padding_idx=0)
        self.register_buffer("item_features", item_features)
        user_width = dim + USER_FEATURES + (dim if config.pooling == "mean" else 0)
        self.user_projection = nn.Sequential(
            nn.Linear(user_width, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, dim),
        )
        self.item_projection = nn.Sequential(
            nn.Linear(dim + item_features.shape[1], config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, dim),
        )

    def _normalize(self, vectors: Tensor) -> Tensor:
        return (
            F.normalize(vectors, dim=-1)
            if self.config.similarity == "cosine"
            else vectors
        )

    def encode_users(self, users: Tensor, history: Tensor, numeric: Tensor) -> Tensor:
        features = [self.user_embedding(users), numeric]
        if self.config.pooling == "mean":
            features.append(masked_mean(self.item_embedding(history), history.ne(0)))
        return self._normalize(self.user_projection(torch.cat(features, dim=-1)))

    def encode_items(self, items: Tensor) -> Tensor:
        features = torch.cat(
            (self.item_embedding(items), self.item_features[items]), dim=-1
        )
        return self._normalize(self.item_projection(features))

    def forward(
        self, users: Tensor, history: Tensor, numeric: Tensor, items: Tensor
    ) -> Tensor:
        query = self.encode_users(users, history, numeric)
        candidates = self.encode_items(items)
        if items.ndim == 1:
            return query @ candidates.T
        return (query.unsqueeze(1) * candidates).sum(dim=-1)


def retrieval_loss(
    logits: Tensor, valid: Tensor, positives: Tensor, loss: Loss
) -> Tensor:
    """Average over rows with a valid alternative; each row has one positive."""
    target = logits.gather(1, positives[:, None])
    negative = valid.clone()
    negative.scatter_(1, positives[:, None], False)
    counts = negative.sum(dim=1)
    if loss == "softmax":
        row_loss = (
            logits.masked_fill(~valid, -torch.inf).logsumexp(dim=1) - target[:, 0]
        )
    elif loss == "bpr":
        margins = (logits - target).masked_fill(~negative, 0)
        row_loss = (F.softplus(margins) * negative).sum(dim=1) / counts.clamp_min(1)
    else:
        raise ValueError(f"Unsupported retrieval loss: {loss}")
    return (row_loss * counts.gt(0)).sum() / counts.gt(0).sum().clamp_min(1)


@torch.inference_mode()
def item_embeddings(model: TwoTower, items: Tensor, batch_size: int) -> Tensor:
    """Encode item IDs in order with bounded working memory."""
    if batch_size <= 0:
        raise ValueError("Embedding batch size must be positive")
    if not len(items):
        return model.item_embedding.weight.new_empty((0, model.config.embedding_dim))
    return torch.cat([model.encode_items(chunk) for chunk in items.split(batch_size)])
