"""Wire the frozen recommenders to the budget cascade's stage interface."""

import lightgbm
import numpy as np
import pandas as pd

from readams.evaluation.ranking import RankingReplay, score_order
from readams.ranking.examples import RankingFeatures
from readams.reranking.mmr import rerank_positions
from readams.retrieval.baselines import ItemIds
from readams.retrieval.faiss_index import FaissIndex

from .cascade import Candidates, CascadeRequest, UserContext
from .controller import Profile


class ModelStages:
    """Pointwise ranking and embedding MMR over an earlier HNSW catalogue."""

    def __init__(
        self,
        replay: RankingReplay,
        index: FaissIndex,
        ranker: lightgbm.Booster,
        threads: int,
    ) -> None:
        self.frozen = replay.generator
        self.tower = self.frozen.replay
        self.index = index
        self.items = replay.items
        if (
            index.config.algorithm != "hnsw"
            or index.config.similarity != self.items.similarity
            or index.source_sha256 != replay.inputs_sha256["item_vectors"]
            or index.dimension != self.items.embeddings.shape[1]
            or not np.array_equal(index.item_ids, self.items.item_ids)
        ):
            raise ValueError(
                "Policy replay requires HNSW built from the early tower item export"
            )
        self.features = RankingFeatures(replay.data.training, replay.catalogue)
        self.ranker = ranker
        self.threads = threads

    def context(self, request: CascadeRequest) -> UserContext:
        data = self.tower.data
        ids = data.encode_users(np.array([request.user_id], dtype=np.int64))
        prior = data.prior_exposure_counts(
            ids, np.array([request.time_ms], dtype=np.int64)
        )
        encoded = int(ids[0]) if self.tower.loaded.trained_users[ids[0]] else 0
        return UserContext(encoded, int(prior[0]))

    def retrieve(
        self, request: CascadeRequest, user: UserContext, profile: Profile
    ) -> Candidates:
        users = np.array([user.encoded_user], dtype=np.int64)
        times = np.array([request.time_ms], dtype=np.int64)
        result = self.index.search(
            self.tower.encode(users, times),
            profile.retrieve,
            allowed_item_ids=request.allowed_item_ids,
            ef_search=profile.ef_search,
        )
        valid = result.item_ids[0] >= 0
        ids, scores = (
            result.item_ids[0, valid],
            result.scores[0, valid].astype(np.float64),
        )
        order = np.lexsort((ids, -scores))
        return Candidates(ids[order], scores[order])

    def rank(
        self, request: CascadeRequest, candidates: Candidates, width: int
    ) -> Candidates:
        ids = candidates.ids[:width]
        ranks = np.arange(1, len(ids) + 1, dtype=np.int64)
        rows = pd.DataFrame(
            {
                "video_id": ids,
                "retrieval_score": candidates.scores[:width],
                "retrieval_rank": ranks,
                "retrieval_fallback": False,
                "user_id": request.user_id,
                "anchor_ms": request.time_ms,
                "tab": request.tab,
            }
        )
        scores = np.asarray(
            self.ranker.predict(
                self.features.transform(rows),
                validate_features=True,
                num_threads=self.threads,
            ),
            dtype=np.float64,
        )
        order = score_order(ids, ranks, scores)
        return Candidates(ids[order], scores[order])

    def rerank(self, candidates: Candidates, width: int, k: int) -> ItemIds:
        ids = candidates.ids[:width]
        positions = np.searchsorted(self.items.item_ids, ids)
        selected = rerank_positions(
            ids,
            candidates.scores[:width],
            self.items.embeddings[positions],
            k=k,
            limit=width,
            relevance_weight=0.75,
        )
        return ids[selected]

    def fallback(self, request: CascadeRequest, k: int) -> ItemIds:
        return self.frozen.popular(k, request.allowed_item_ids)
