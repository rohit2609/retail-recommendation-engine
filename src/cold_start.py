from __future__ import annotations

import pandas as pd

from src.ingestion.schema import DatasetSchema


def cold_start_recommendations(
    train: pd.DataFrame,
    schema: DatasetSchema,
    k: int = 10,
    category: str | None = None,
    brand: str | None = None,
) -> list[dict[str, float | str]]:
    pool = train
    if category and schema.category:
        pool = pool[pool[schema.category].astype(str) == category]
    if brand and schema.brand:
        pool = pool[pool[schema.brand].astype(str) == brand]
    if pool.empty:
        pool = train
    scores = pool.groupby(schema.item_id)["target"].sum().sort_values(ascending=False).head(k)
    return [{"item_id": str(item_id), "score": float(score), "strategy": "metadata_popularity"} for item_id, score in scores.items()]
