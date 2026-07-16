from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from src.preprocessing.processor import InteractionData


class BaseRecommender(ABC):
    name = "base"

    @abstractmethod
    def fit(self, train: pd.DataFrame, data: InteractionData) -> "BaseRecommender":
        raise NotImplementedError

    @abstractmethod
    def recommend(self, user_id: str, k: int = 10, exclude_seen: bool = True) -> list[dict[str, float | str]]:
        raise NotImplementedError

    def similar_items(self, item_id: str, k: int = 10) -> list[dict[str, float | str]]:
        return []

    def similar_users(self, user_id: str, k: int = 10) -> list[dict[str, float | str]]:
        return []
