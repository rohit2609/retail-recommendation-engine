from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from src.preprocessing.processor import InteractionData
from .base import BaseRecommender


class MatrixFactorizationRecommender(BaseRecommender):
    name = "matrix_factorization"

    def __init__(self, n_factors: int = 32, algorithm: str = "svd", random_state: int = 42) -> None:
        self.n_factors = n_factors
        self.algorithm = algorithm
        self.random_state = random_state
        self.data: InteractionData | None = None
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.user_seen: dict[str, set[str]] = {}

    def fit(self, train: pd.DataFrame, data: InteractionData) -> "MatrixFactorizationRecommender":
        self.data = data
        matrix = sparse.csr_matrix(
            (train["target"], (train["user_idx"], train["item_idx"])),
            shape=(len(data.user_to_idx), len(data.item_to_idx)),
        )
        n_components = min(self.n_factors, max(2, min(matrix.shape) - 1))
        svd = TruncatedSVD(n_components=n_components, random_state=self.random_state)
        self.user_factors = svd.fit_transform(matrix)
        self.item_factors = svd.components_.T
        self.user_seen = train.groupby(data.schema.user_id)[data.schema.item_id].agg(lambda s: set(s.astype(str))).to_dict()
        return self

    def recommend(self, user_id: str, k: int = 10, exclude_seen: bool = True) -> list[dict[str, float | str]]:
        if self.data is None or self.user_factors is None or self.item_factors is None or user_id not in self.data.user_to_idx:
            return []
        user_idx = self.data.user_to_idx[user_id]
        scores = self.user_factors[user_idx] @ self.item_factors.T
        seen = self.user_seen.get(user_id, set()) if exclude_seen else set()
        recs = []
        for idx in np.argsort(-scores):
            item_id = self.data.idx_to_item[int(idx)]
            if item_id not in seen:
                recs.append({"item_id": item_id, "score": float(scores[idx]), "model": f"{self.name}_{self.algorithm}"})
            if len(recs) >= k:
                break
        return recs
