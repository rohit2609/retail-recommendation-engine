from __future__ import annotations

import pandas as pd

from src.ingestion.schema import DatasetSchema


def user_affinity_profile(user_id: str, train: pd.DataFrame, schema: DatasetSchema) -> dict[str, object]:
    history = train[train[schema.user_id].astype(str) == str(user_id)]
    profile: dict[str, object] = {"user_id": user_id, "known_user": not history.empty}
    if history.empty:
        profile["fallback"] = "popularity, onboarding categories, demographic defaults"
        return profile
    if schema.category:
        profile["category_affinity"] = history.groupby(schema.category)["target"].sum().sort_values(ascending=False).head(10).to_dict()
    if schema.brand:
        profile["brand_affinity"] = history.groupby(schema.brand)["target"].sum().sort_values(ascending=False).head(10).to_dict()
    if schema.price:
        profile["price_affinity"] = {
            "avg": float(history[schema.price].mean()),
            "median": float(history[schema.price].median()),
        }
    if schema.timestamp:
        profile["time_of_day_preference"] = history[schema.timestamp].dt.hour.value_counts().head(6).to_dict()
    return profile
