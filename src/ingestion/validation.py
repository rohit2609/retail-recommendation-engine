from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .schema import DatasetSchema


def build_quality_report(df: pd.DataFrame, schema: DatasetSchema) -> dict[str, Any]:
    report: dict[str, Any] = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "schema": schema.to_dict(),
        "missing_values": df.isna().sum().sort_values(ascending=False).astype(int).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "unique_users": int(df[schema.user_id].nunique()),
        "unique_items": int(df[schema.item_id].nunique()),
    }
    density_denominator = max(report["unique_users"] * report["unique_items"], 1)
    report["interaction_density"] = float(len(df) / density_denominator)
    report["sparsity"] = float(1.0 - min(report["interaction_density"], 1.0))
    report["user_activity"] = df.groupby(schema.user_id).size().describe(percentiles=[0.5, 0.9, 0.99]).to_dict()
    report["item_popularity"] = df.groupby(schema.item_id).size().describe(percentiles=[0.5, 0.9, 0.99]).to_dict()
    if schema.timestamp:
        timestamps = pd.to_datetime(df[schema.timestamp], errors="coerce")
        report["timestamp"] = {
            "missing_or_invalid": int(timestamps.isna().sum()),
            "min": str(timestamps.min()),
            "max": str(timestamps.max()),
            "is_monotonic": bool(timestamps.is_monotonic_increasing),
        }
    if schema.rating:
        ratings = pd.to_numeric(df[schema.rating], errors="coerce")
        report["rating"] = ratings.describe().replace({np.nan: None}).to_dict()
    if schema.event_type:
        report["event_type_distribution"] = df[schema.event_type].fillna("unknown").value_counts().to_dict()
    if schema.category:
        report["category_distribution"] = df[schema.category].fillna("unknown").value_counts().head(50).to_dict()
    if schema.brand:
        report["brand_distribution"] = df[schema.brand].fillna("unknown").value_counts().head(50).to_dict()
    return report
