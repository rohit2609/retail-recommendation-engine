from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.cold_start import cold_start_recommendations
from src.config import AppConfig, load_config
from src.dashboard import create_dashboards
from src.evaluation import benchmark_models
from src.explainability import explain_recommendation
from src.ingestion import build_quality_report, infer_schema, load_interactions
from src.personalization import user_affinity_profile
from src.preprocessing import build_feature_table, preprocess_interactions, temporal_train_test_split
from src.ranking import LearningToRanker, build_ranking_dataset, diversify_recommendations
from src.retrieval import (
    ItemKNNRecommender,
    LightFMHybridRecommender,
    MatrixFactorizationRecommender,
    NeuralCFRecommender,
    PopularityRecommender,
    SequentialRecommender,
    TwoTowerRecommender,
    UserKNNRecommender,
)
from src.utils import configure_logging, ensure_dirs, seed_everything, timer, write_json

LOGGER = logging.getLogger(__name__)


def _fit_models(train: pd.DataFrame, data, config: AppConfig) -> tuple[list[Any], list[dict[str, Any]]]:
    model_cfg = config.raw.get("models", {})
    random_state = config.random_state
    candidates = [
        PopularityRecommender(),
        PopularityRecommender(mode="recently_popular"),
        ItemKNNRecommender(metric="cosine", neighbors=int(model_cfg.get("knn_neighbors", 40))),
        ItemKNNRecommender(metric="pearson", neighbors=int(model_cfg.get("knn_neighbors", 40))),
        UserKNNRecommender(neighbors=int(model_cfg.get("knn_neighbors", 40))),
        MatrixFactorizationRecommender(n_factors=int(model_cfg.get("matrix_factors", [16])[0]), algorithm="svd", random_state=random_state),
        MatrixFactorizationRecommender(n_factors=int(model_cfg.get("matrix_factors", [16])[-1]), algorithm="als_compatible", random_state=random_state),
        NeuralCFRecommender(
            embedding_dim=int(model_cfg.get("neural", {}).get("embedding_dim", 32)),
            epochs=int(model_cfg.get("neural", {}).get("epochs", 2)),
            random_state=random_state,
        ),
        TwoTowerRecommender(
            embedding_dim=int(model_cfg.get("neural", {}).get("embedding_dim", 32)),
            epochs=1,
            random_state=random_state,
        ),
        LightFMHybridRecommender(n_factors=32, algorithm="hybrid_svd", random_state=random_state),
        SequentialRecommender(),
    ]
    fitted = []
    runtime = []
    for model in candidates:
        with timer() as stats:
            LOGGER.info("Training %s", model.name)
            model.fit(train, data)
        runtime.append({"model": model.name, "training_time_seconds": stats["seconds"]})
        fitted.append(model)
    return fitted, runtime


def _candidate_frame(models: list[Any], users: list[str], k: int) -> pd.DataFrame:
    rows = []
    for model in models:
        for user_id in users:
            for rec in model.recommend(user_id, k=k * 3):
                rows.append(
                    {
                        "user_id": user_id,
                        "item_id": str(rec["item_id"]),
                        "retrieval_score": float(rec.get("score", 0.0)),
                        "retrieval_model": model.name,
                    }
                )
    if not rows:
        return pd.DataFrame(columns=["user_id", "item_id", "retrieval_score", "retrieval_model"])
    return pd.DataFrame(rows).sort_values("retrieval_score", ascending=False).drop_duplicates(["user_id", "item_id"])


def run_benchmark(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    configure_logging()
    config = load_config(config_path)
    seed_everything(config.random_state)
    ensure_dirs(config.data_dir, config.models_dir, config.outputs_dir)
    raw = load_interactions(config.data_dir, seed=config.random_state)
    schema = infer_schema(raw, config.raw.get("schema", {}))
    quality = build_quality_report(raw, schema)
    write_json(config.outputs_dir / "data_quality_report.json", quality)
    data = preprocess_interactions(raw, schema, config.raw)
    train, test = temporal_train_test_split(data, float(config.raw.get("preprocessing", {}).get("test_size", 0.2)))
    user_features, item_features = build_feature_table(train, schema)
    user_features.to_csv(config.outputs_dir / "user_features.csv", index=False)
    item_features.to_csv(config.outputs_dir / "item_features.csv", index=False)
    models, runtimes = _fit_models(train, data, config)
    k = int(config.raw.get("models", {}).get("top_k", 10))
    eval_users = sorted(test[schema.user_id].astype(str).unique())[:200]
    benchmark, recs_by_model = benchmark_models(models, eval_users, train, test, schema, k=k)
    for runtime in runtimes:
        benchmark.loc[benchmark["model"] == runtime["model"], "training_time_seconds"] = runtime["training_time_seconds"]
    candidates = _candidate_frame(models[:6], eval_users, k)
    ranker = None
    reranked: dict[str, list[dict[str, float | str]]] = {}
    if not candidates.empty:
        rank_data = build_ranking_dataset(candidates, train, test, schema)
        ranker = LearningToRanker(model_name=config.raw.get("ranking", {}).get("model", "lightgbm"), random_state=config.random_state).fit(rank_data)
        ranked = ranker.rank(rank_data, k=k)
        for user_id, group in ranked.groupby("user_id"):
            recs = group.rename(columns={"rank_score": "score"}).to_dict("records")
            reranked[str(user_id)] = diversify_recommendations(
                recs,
                train,
                schema,
                diversity_lambda=float(config.raw.get("reranking", {}).get("diversity_lambda", 0.25)),
                k=k,
            )
    best_model_name = str(benchmark.iloc[0]["model"]) if not benchmark.empty else models[0].name
    best_model = next((model for model in models if model.name == best_model_name), models[0])
    sample_user = eval_users[0] if eval_users else next(iter(data.user_to_idx))
    sample_recs = reranked.get(sample_user) or recs_by_model.get(best_model.name, {}).get(sample_user, [])
    sample_explanation = explain_recommendation(
        sample_user,
        str(sample_recs[0]["item_id"]) if sample_recs else "",
        train,
        schema,
        ranker.feature_importances_ if ranker else {},
    )
    benchmark.to_csv(config.outputs_dir / "model_benchmark.csv", index=False)
    write_json(config.outputs_dir / "model_benchmark.json", benchmark.to_dict(orient="records"))
    write_json(config.outputs_dir / "training_runtime.json", runtimes)
    write_json(config.outputs_dir / "sample_recommendations.json", {"user_id": sample_user, "recommendations": sample_recs})
    write_json(config.outputs_dir / "sample_explanation.json", sample_explanation)
    write_json(config.outputs_dir / "cold_start_recommendations.json", cold_start_recommendations(train, schema, k=k))
    write_json(config.outputs_dir / "user_affinity_profile.json", user_affinity_profile(sample_user, train, schema))
    dashboard_paths = create_dashboards(train, benchmark, schema, config.outputs_dir)
    artifact = {
        "schema": schema,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "fallback_model": models[0],
        "ranker": ranker,
        "train": train,
        "benchmark": benchmark,
        "config": config.raw,
    }
    joblib.dump(artifact, config.models_dir / "benchmark.joblib")
    return {
        "schema": schema.to_dict(),
        "rows": len(data.interactions),
        "train_rows": len(train),
        "test_rows": len(test),
        "best_model": best_model_name,
        "benchmark": benchmark.to_dict(orient="records"),
        "dashboards": dashboard_paths,
        "artifact": str(config.models_dir / "benchmark.joblib"),
    }


if __name__ == "__main__":
    result = run_benchmark()
    print(pd.DataFrame(result["benchmark"]).head().to_string(index=False))
