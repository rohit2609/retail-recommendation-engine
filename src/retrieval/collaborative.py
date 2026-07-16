from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing.processor import InteractionData
from .base import BaseRecommender


class _KNNBase(BaseRecommender):
    axis_name = "item"

    def __init__(self, metric: str = "cosine", neighbors: int = 40) -> None:
        self.metric = metric
        self.neighbors = neighbors
        self.data: InteractionData | None = None
        self.train: pd.DataFrame | None = None
        self.matrix: sparse.csr_matrix | None = None
        self.similarity: np.ndarray | None = None
        self.user_seen: dict[str, set[str]] = {}

    def _build_matrix(self, train: pd.DataFrame, data: InteractionData) -> sparse.csr_matrix:
        return sparse.csr_matrix(
            (train["target"], (train["user_idx"], train["item_idx"])),
            shape=(len(data.user_to_idx), len(data.item_to_idx)),
        )


class ItemKNNRecommender(_KNNBase):
    name = "item_knn"

    def fit(self, train: pd.DataFrame, data: InteractionData) -> "ItemKNNRecommender":
        self.data = data
        self.train = train
        self.matrix = self._build_matrix(train, data)
        item_matrix = self.matrix.T
        if self.metric == "pearson":
            dense = item_matrix.toarray()
            dense = dense - dense.mean(axis=1, keepdims=True)
            self.similarity = np.corrcoef(dense)
            self.similarity = np.nan_to_num(self.similarity)
        else:
            self.similarity = cosine_similarity(item_matrix)
        self.user_seen = train.groupby(data.schema.user_id)[data.schema.item_id].agg(lambda s: set(s.astype(str))).to_dict()
        return self

    def recommend(self, user_id: str, k: int = 10, exclude_seen: bool = True) -> list[dict[str, float | str]]:
        if self.data is None or self.matrix is None or self.similarity is None:
            raise RuntimeError("Model is not fitted.")
        if user_id not in self.data.user_to_idx:
            return []
        user_idx = self.data.user_to_idx[user_id]
        scores = self.matrix[user_idx].toarray().ravel() @ self.similarity
        seen = self.user_seen.get(user_id, set()) if exclude_seen else set()
        order = np.argsort(-scores)
        recs = []
        for idx in order:
            item_id = self.data.idx_to_item[int(idx)]
            if item_id not in seen and scores[idx] > 0:
                recs.append({"item_id": item_id, "score": float(scores[idx]), "model": self.name})
            if len(recs) >= k:
                break
        return recs

    def similar_items(self, item_id: str, k: int = 10) -> list[dict[str, float | str]]:
        if self.data is None or self.similarity is None or item_id not in self.data.item_to_idx:
            return []
        idx = self.data.item_to_idx[item_id]
        order = np.argsort(-self.similarity[idx])
        return [
            {"item_id": self.data.idx_to_item[int(other)], "score": float(self.similarity[idx, other])}
            for other in order
            if int(other) != idx
        ][:k]


class UserKNNRecommender(_KNNBase):
    name = "user_knn"

    def fit(self, train: pd.DataFrame, data: InteractionData) -> "UserKNNRecommender":
        self.data = data
        self.train = train
        self.matrix = self._build_matrix(train, data)
        self.similarity = cosine_similarity(self.matrix)
        self.user_seen = train.groupby(data.schema.user_id)[data.schema.item_id].agg(lambda s: set(s.astype(str))).to_dict()
        return self

    def recommend(self, user_id: str, k: int = 10, exclude_seen: bool = True) -> list[dict[str, float | str]]:
        if self.data is None or self.matrix is None or self.similarity is None or user_id not in self.data.user_to_idx:
            return []
        user_idx = self.data.user_to_idx[user_id]
        sims = self.similarity[user_idx].copy()
        sims[user_idx] = 0
        top_users = np.argsort(-sims)[: self.neighbors]
        scores = sims[top_users] @ self.matrix[top_users].toarray()
        seen = self.user_seen.get(user_id, set()) if exclude_seen else set()
        recs = []
        for idx in np.argsort(-scores):
            item_id = self.data.idx_to_item[int(idx)]
            if item_id not in seen and scores[idx] > 0:
                recs.append({"item_id": item_id, "score": float(scores[idx]), "model": self.name})
            if len(recs) >= k:
                break
        return recs

    def similar_users(self, user_id: str, k: int = 10) -> list[dict[str, float | str]]:
        if self.data is None or self.similarity is None or user_id not in self.data.user_to_idx:
            return []
        idx = self.data.user_to_idx[user_id]
        order = np.argsort(-self.similarity[idx])
        return [
            {"user_id": self.data.idx_to_user[int(other)], "score": float(self.similarity[idx, other])}
            for other in order
            if int(other) != idx
        ][:k]
