from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.ingestion.schema import DatasetSchema


@dataclass
class InteractionData:
    interactions: pd.DataFrame
    schema: DatasetSchema
    user_to_idx: dict[str, int]
    item_to_idx: dict[str, int]
    idx_to_user: dict[int, str]
    idx_to_item: dict[int, str]


def _interaction_weight(df: pd.DataFrame, schema: DatasetSchema, weights: dict[str, float]) -> pd.Series:
    if schema.event_type and schema.event_type in df:
        return df[schema.event_type].fillna("view").map(weights).fillna(1.0).astype(float)
    if schema.rating and schema.rating in df:
        return pd.to_numeric(df[schema.rating], errors="coerce").fillna(1.0).astype(float)
    return pd.Series(np.ones(len(df)), index=df.index, dtype=float)


def preprocess_interactions(df: pd.DataFrame, schema: DatasetSchema, config: dict[str, Any]) -> InteractionData:
    cfg = config.get("preprocessing", {})
    work = df.copy()
    work = work.dropna(subset=[schema.user_id, schema.item_id]).drop_duplicates()
    if schema.timestamp:
        work[schema.timestamp] = pd.to_datetime(work[schema.timestamp], errors="coerce")
        work = work.dropna(subset=[schema.timestamp])
    if not schema.session_id:
        work["session_id_generated"] = work[schema.user_id].astype(str) + "_" + (np.arange(len(work)) // 5).astype(str)
        schema.session_id = "session_id_generated"
    work["interaction_weight"] = _interaction_weight(work, schema, cfg.get("implicit_event_weights", {}))
    if schema.timestamp:
        max_ts = work[schema.timestamp].max()
        age_days = (max_ts - work[schema.timestamp]).dt.total_seconds() / 86400.0
        work["time_decay"] = np.exp(-age_days / 90.0)
    else:
        work["time_decay"] = 1.0
    work["target"] = work["interaction_weight"] * work["time_decay"]
    min_user = int(cfg.get("min_user_interactions", 1))
    min_item = int(cfg.get("min_item_interactions", 1))
    user_counts = work[schema.user_id].value_counts()
    item_counts = work[schema.item_id].value_counts()
    work = work[
        work[schema.user_id].isin(user_counts[user_counts >= min_user].index)
        & work[schema.item_id].isin(item_counts[item_counts >= min_item].index)
    ].copy()
    users = sorted(work[schema.user_id].astype(str).unique())
    items = sorted(work[schema.item_id].astype(str).unique())
    user_to_idx = {user: idx for idx, user in enumerate(users)}
    item_to_idx = {item: idx for idx, item in enumerate(items)}
    work["user_idx"] = work[schema.user_id].astype(str).map(user_to_idx)
    work["item_idx"] = work[schema.item_id].astype(str).map(item_to_idx)
    return InteractionData(
        interactions=work.reset_index(drop=True),
        schema=schema,
        user_to_idx=user_to_idx,
        item_to_idx=item_to_idx,
        idx_to_user={idx: user for user, idx in user_to_idx.items()},
        idx_to_item={idx: item for item, idx in item_to_idx.items()},
    )


def temporal_train_test_split(data: InteractionData, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = data.interactions
    timestamp = data.schema.timestamp
    if timestamp:
        ordered = df.sort_values([data.schema.user_id, timestamp])
    else:
        ordered = df.sort_values([data.schema.user_id]).copy()
        ordered["_row_order"] = np.arange(len(ordered))
    test_parts = []
    train_parts = []
    for _, group in ordered.groupby(data.schema.user_id, sort=False):
        n_test = max(1, int(round(len(group) * test_size))) if len(group) > 1 else 0
        test_parts.append(group.tail(n_test))
        train_parts.append(group.iloc[:-n_test] if n_test else group)
    train = pd.concat(train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True) if test_parts else ordered.iloc[:0].copy()
    return train, test
