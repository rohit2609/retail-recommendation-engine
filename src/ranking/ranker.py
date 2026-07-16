from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from src.ingestion.schema import DatasetSchema

LOGGER = logging.getLogger(__name__)


FEATURE_COLUMNS = [
    "retrieval_score",
    "item_popularity",
    "item_unique_users",
    "item_avg_weight",
    "user_interactions",
    "user_unique_items",
    "user_avg_weight",
    "price",
]


def build_ranking_dataset(
    candidates: pd.DataFrame,
    train: pd.DataFrame,
    labels: pd.DataFrame,
    schema: DatasetSchema,
) -> pd.DataFrame:
    item_features = train.groupby(schema.item_id).agg(
        item_popularity=("user_idx", "size"),
        item_unique_users=("user_idx", "nunique"),
        item_avg_weight=("interaction_weight", "mean"),
    )
    if schema.price:
        item_features["price"] = train.groupby(schema.item_id)[schema.price].mean()
    user_features = train.groupby(schema.user_id).agg(
        user_interactions=("item_idx", "size"),
        user_unique_items=("item_idx", "nunique"),
        user_avg_weight=("interaction_weight", "mean"),
    )
    positive = labels[[schema.user_id, schema.item_id]].drop_duplicates().assign(label=1)
    frame = candidates.merge(item_features, left_on="item_id", right_index=True, how="left")
    frame = frame.merge(user_features, left_on="user_id", right_index=True, how="left")
    frame = frame.merge(positive, on=["user_id", "item_id"], how="left")
    frame["label"] = frame["label"].fillna(0)
    for column in FEATURE_COLUMNS:
        if column not in frame:
            frame[column] = 0.0
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    return frame


class LearningToRanker:
    name = "learning_to_rank"

    def __init__(self, model_name: str = "lightgbm", random_state: int = 42) -> None:
        self.model_name = model_name
        self.random_state = random_state
        self.model: Any | None = None
        self.feature_importances_: dict[str, float] = {}

    def fit(self, frame: pd.DataFrame) -> "LearningToRanker":
        x = frame[FEATURE_COLUMNS]
        y = frame["label"].astype(float)
        if y.nunique() < 2:
            LOGGER.warning("Ranking labels have one class; fitting fallback regressor.")
        if self.model_name == "lightgbm":
            try:
                from lightgbm import LGBMRanker

                groups = frame.groupby("user_id").size().to_numpy()
                self.model = LGBMRanker(n_estimators=50, random_state=self.random_state)
                self.model.fit(x, y, group=groups)
            except Exception:
                self.model = GradientBoostingRegressor(random_state=self.random_state).fit(x, y)
        elif self.model_name == "xgboost":
            try:
                from xgboost import XGBRanker

                groups = frame.groupby("user_id").size().to_numpy()
                self.model = XGBRanker(n_estimators=50, random_state=self.random_state, objective="rank:pairwise")
                self.model.fit(x, y, group=groups)
            except Exception:
                self.model = GradientBoostingRegressor(random_state=self.random_state).fit(x, y)
        else:
            self.model = GradientBoostingRegressor(random_state=self.random_state).fit(x, y)
        importances = getattr(self.model, "feature_importances_", np.zeros(len(FEATURE_COLUMNS)))
        self.feature_importances_ = {name: float(value) for name, value in zip(FEATURE_COLUMNS, importances)}
        return self

    def rank(self, frame: pd.DataFrame, k: int = 10) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Ranker is not fitted.")
        scored = frame.copy()
        scored["rank_score"] = self.model.predict(scored[FEATURE_COLUMNS])
        return scored.sort_values(["user_id", "rank_score"], ascending=[True, False]).groupby("user_id").head(k)
