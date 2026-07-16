from __future__ import annotations

import time

import pandas as pd

from src.evaluation.metrics import evaluate_recommendations
from src.ingestion.schema import DatasetSchema
from src.retrieval.base import BaseRecommender


def benchmark_models(
    models: list[BaseRecommender],
    users: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    schema: DatasetSchema,
    k: int = 10,
) -> tuple[pd.DataFrame, dict[str, dict[str, list[dict[str, float | str]]]]]:
    rows = []
    recs_by_model: dict[str, dict[str, list[dict[str, float | str]]]] = {}
    for model in models:
        start = time.perf_counter()
        recommendations = {user_id: model.recommend(user_id, k=k) for user_id in users}
        inference_time = (time.perf_counter() - start) / max(len(users), 1)
        metrics = evaluate_recommendations(recommendations, test, train, schema, k=k)
        rows.append(
            {
                "model": model.name,
                **metrics,
                "inference_time_ms_per_user": inference_time * 1000.0,
                "interpretability": "high" if "popularity" in model.name or "knn" in model.name else "medium",
                "production_readiness": "high" if model.name in {"popularity", "item_knn", "matrix_factorization"} else "medium",
            }
        )
        recs_by_model[model.name] = recommendations
    return pd.DataFrame(rows).sort_values([f"ndcg@{k}", f"recall@{k}"], ascending=False), recs_by_model
