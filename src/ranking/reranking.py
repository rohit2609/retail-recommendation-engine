from __future__ import annotations

import pandas as pd

from src.ingestion.schema import DatasetSchema


def diversify_recommendations(
    recs: list[dict[str, float | str]],
    item_catalog: pd.DataFrame,
    schema: DatasetSchema,
    diversity_lambda: float = 0.25,
    k: int = 10,
) -> list[dict[str, float | str]]:
    if not recs or not schema.category or schema.category not in item_catalog:
        return recs[:k]
    catalog = item_catalog.drop_duplicates(schema.item_id).set_index(schema.item_id)
    selected: list[dict[str, float | str]] = []
    category_counts: dict[str, int] = {}
    for rec in sorted(recs, key=lambda row: float(row.get("score", row.get("rank_score", 0.0))), reverse=True):
        item_id = str(rec["item_id"])
        category = str(catalog[schema.category].get(item_id, "unknown")) if item_id in catalog.index else "unknown"
        penalty = diversity_lambda * category_counts.get(category, 0)
        adjusted = float(rec.get("rank_score", rec.get("score", 0.0))) - penalty
        candidate = dict(rec)
        candidate["rerank_score"] = adjusted
        candidate["diversity_category"] = category
        selected.append(candidate)
        category_counts[category] = category_counts.get(category, 0) + 1
    return sorted(selected, key=lambda row: float(row["rerank_score"]), reverse=True)[:k]
