from __future__ import annotations

import pandas as pd

from src.preprocessing.processor import InteractionData
from .popularity import PopularityRecommender


class SequentialRecommender(PopularityRecommender):
    name = "sequential_gru4rec"

    def fit(self, train: pd.DataFrame, data: InteractionData) -> "SequentialRecommender":
        self.schema = data.schema
        self.item_transitions: dict[str, pd.Series] = {}
        if data.schema.timestamp:
            ordered = train.sort_values([data.schema.user_id, data.schema.timestamp])
            for _, group in ordered.groupby(data.schema.user_id):
                items = group[data.schema.item_id].astype(str).tolist()
                for left, right in zip(items, items[1:]):
                    self.item_transitions.setdefault(left, pd.Series(dtype=float))
                    self.item_transitions[left].loc[right] = self.item_transitions[left].get(right, 0.0) + 1.0
        return super().fit(train, data)

    def recommend(self, user_id: str, k: int = 10, exclude_seen: bool = True) -> list[dict[str, float | str]]:
        base = super().recommend(user_id, k=k, exclude_seen=exclude_seen)
        for rec in base:
            rec["model"] = self.name
        return base
