from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd


@dataclass
class DatasetSchema:
    user_id: str
    item_id: str
    timestamp: str | None = None
    rating: str | None = None
    event_type: str | None = None
    category: str | None = None
    brand: str | None = None
    price: str | None = None
    session_id: str | None = None
    user_metadata: list[str] | None = None
    item_metadata: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ALIASES = {
    "user_id": ["user_id", "userid", "customer_id", "customerid", "member_id", "uid", "user"],
    "item_id": ["item_id", "itemid", "product_id", "productid", "sku", "asin", "content_id", "iid", "item"],
    "timestamp": ["timestamp", "time", "event_time", "created_at", "date", "datetime", "ts"],
    "rating": ["rating", "stars", "score", "review_score"],
    "event_type": ["event_type", "event", "action", "interaction_type", "behavior", "feedback"],
    "category": ["category", "cat", "category_name", "product_category", "department"],
    "brand": ["brand", "brand_name", "manufacturer"],
    "price": ["price", "amount", "sale_price", "unit_price"],
    "session_id": ["session_id", "session", "visit_id", "basket_id"],
}


def _match(columns: list[str], candidates: list[str]) -> str | None:
    normalized = {column.lower().replace(" ", "_").replace("-", "_"): column for column in columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def infer_schema(df: pd.DataFrame, overrides: dict[str, Any] | None = None) -> DatasetSchema:
    overrides = overrides or {}
    columns = list(df.columns)
    values: dict[str, str | None] = {}
    for field, aliases in ALIASES.items():
        override = overrides.get(field)
        values[field] = override if override in df.columns else _match(columns, aliases)
    if not values["user_id"] or not values["item_id"]:
        raise ValueError("Could not infer user_id and item_id columns. Set schema overrides in configs/config.yaml.")
    metadata_candidates = [column for column in columns if column not in set(values.values())]
    return DatasetSchema(
        user_id=values["user_id"] or "",
        item_id=values["item_id"] or "",
        timestamp=values["timestamp"],
        rating=values["rating"],
        event_type=values["event_type"],
        category=values["category"],
        brand=values["brand"],
        price=values["price"],
        session_id=values["session_id"],
        user_metadata=overrides.get("user_metadata") or [c for c in metadata_candidates if c.startswith("user_")],
        item_metadata=overrides.get("item_metadata") or [c for c in metadata_candidates if c.startswith("item_")],
    )
