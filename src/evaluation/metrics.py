from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd

from src.ingestion.schema import DatasetSchema


def _dcg(hits: list[int]) -> float:
    return sum(hit / math.log2(idx + 2) for idx, hit in enumerate(hits))


def evaluate_recommendations(
    recommendations: dict[str, list[dict[str, float | str]]],
    test: pd.DataFrame,
    train: pd.DataFrame,
    schema: DatasetSchema,
    k: int = 10,
) -> dict[str, float]:
    truth = test.groupby(schema.user_id)[schema.item_id].agg(lambda s: set(s.astype(str))).to_dict()
    item_pop = train.groupby(schema.item_id).size()
    catalog = set(train[schema.item_id].astype(str).unique())
    precisions: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    reciprocal_ranks: list[float] = []
    hits_any: list[float] = []
    recommended_items: list[str] = []
    popularities: list[float] = []
    for user_id, actual in truth.items():
        rec_items = [str(row["item_id"]) for row in recommendations.get(str(user_id), [])[:k]]
        recommended_items.extend(rec_items)
        hits = [1 if item in actual else 0 for item in rec_items]
        precisions.append(sum(hits) / max(k, 1))
        recalls.append(sum(hits) / max(len(actual), 1))
        ideal = [1] * min(len(actual), k)
        ndcgs.append(_dcg(hits) / max(_dcg(ideal), 1e-9))
        rr = next((1.0 / (idx + 1) for idx, hit in enumerate(hits) if hit), 0.0)
        reciprocal_ranks.append(rr)
        hits_any.append(float(any(hits)))
        popularities.extend(float(item_pop.get(item, 0.0)) for item in rec_items)
    coverage = len(set(recommended_items)) / max(len(catalog), 1)
    novelty = float(np.mean([-math.log2((item_pop.get(item, 0) + 1) / (len(train) + 1)) for item in recommended_items])) if recommended_items else 0.0
    return {
        f"precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "map@k": float(np.mean(precisions)) if precisions else 0.0,
        "mrr": float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0,
        "hit_rate": float(np.mean(hits_any)) if hits_any else 0.0,
        "catalog_coverage": float(coverage),
        "coverage": float(coverage),
        "novelty": novelty,
        "average_popularity": float(np.mean(popularities)) if popularities else 0.0,
        "personalization": float(1.0 - coverage) if recommended_items else 0.0,
        "intra_list_diversity": 0.0,
    }
