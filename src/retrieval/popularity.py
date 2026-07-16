from __future__ import annotations

import pandas as pd

from src.preprocessing.processor import InteractionData
from .base import BaseRecommender


class PopularityRecommender(BaseRecommender):
    name = "popularity"

    def __init__(self, mode: str = "most_popular") -> None:
        self.mode = mode
        self.scores: pd.Series | None = None
        self.user_seen: dict[str, set[str]] = {}

    def fit(self, train: pd.DataFrame, data: InteractionData) -> "PopularityRecommender":
        schema = data.schema
        work = train.copy()
        if self.mode == "recently_popular" and schema.timestamp:
            cutoff = work[schema.timestamp].quantile(0.75)
            work = work[work[schema.timestamp] >= cutoff]
        self.scores = work.groupby(schema.item_id)["target"].sum().sort_values(ascending=False)
        self.user_seen = train.groupby(schema.user_id)[schema.item_id].agg(lambda s: set(s.astype(str))).to_dict()
        return self

    def recommend(self, user_id: str, k: int = 10, exclude_seen: bool = True) -> list[dict[str, float | str]]:
        if self.scores is None:
            raise RuntimeError("Model is not fitted.")
        seen = self.user_seen.get(str(user_id), set()) if exclude_seen else set()
        rows = []
        for item_id, score in self.scores.items():
            if str(item_id) not in seen:
                rows.append({"item_id": str(item_id), "score": float(score), "model": self.name})
            if len(rows) >= k:
                break
        return rows
