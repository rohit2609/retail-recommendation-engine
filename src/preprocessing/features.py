from __future__ import annotations

import pandas as pd

from src.ingestion.schema import DatasetSchema


def build_user_features(df: pd.DataFrame, schema: DatasetSchema) -> pd.DataFrame:
    grouped = df.groupby(schema.user_id)
    features = grouped.agg(
        user_interactions=("item_idx", "size"),
        user_unique_items=("item_idx", "nunique"),
        user_avg_weight=("interaction_weight", "mean"),
    )
    if schema.price:
        features["user_avg_spend"] = grouped[schema.price].mean()
    if schema.category:
        features["preferred_category"] = grouped[schema.category].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "unknown")
    if schema.brand:
        features["favorite_brand"] = grouped[schema.brand].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "unknown")
    return features.reset_index()


def build_item_features(df: pd.DataFrame, schema: DatasetSchema) -> pd.DataFrame:
    grouped = df.groupby(schema.item_id)
    features = grouped.agg(
        item_popularity=("user_idx", "size"),
        item_unique_users=("user_idx", "nunique"),
        item_avg_weight=("interaction_weight", "mean"),
    )
    if schema.price:
        features["price"] = grouped[schema.price].mean()
    if schema.category:
        features["category"] = grouped[schema.category].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "unknown")
    if schema.brand:
        features["brand"] = grouped[schema.brand].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "unknown")
    return features.reset_index()


def build_feature_table(df: pd.DataFrame, schema: DatasetSchema) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_user_features(df, schema), build_item_features(df, schema)
