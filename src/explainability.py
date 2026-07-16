from __future__ import annotations

import pandas as pd

from src.ingestion.schema import DatasetSchema


def explain_recommendation(
    user_id: str,
    item_id: str,
    train: pd.DataFrame,
    schema: DatasetSchema,
    feature_importances: dict[str, float] | None = None,
) -> dict[str, object]:
    user_history = train[train[schema.user_id].astype(str) == str(user_id)]
    item_rows = train[train[schema.item_id].astype(str) == str(item_id)]
    reasons: list[str] = []
    if schema.category and not user_history.empty and not item_rows.empty:
        category = str(item_rows[schema.category].mode().iloc[0])
        user_categories = set(user_history[schema.category].astype(str).unique())
        if category in user_categories:
            reasons.append(f"matches preferred category: {category}")
    if schema.brand and not user_history.empty and not item_rows.empty:
        brand = str(item_rows[schema.brand].mode().iloc[0])
        user_brands = set(user_history[schema.brand].astype(str).unique())
        if brand in user_brands:
            reasons.append(f"matches previously engaged brand: {brand}")
    reasons.append("ranked using collaborative signal, popularity, recency, and metadata features")
    return {
        "user_id": user_id,
        "item_id": item_id,
        "reasons": reasons,
        "similar_products_signal": int(item_rows[schema.user_id].nunique()) if not item_rows.empty else 0,
        "feature_importance": feature_importances or {},
    }
