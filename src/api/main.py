from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.cold_start import cold_start_recommendations
from src.explainability import explain_recommendation
from src.monitoring import metrics_response, record_recommendation
from src.personalization import user_affinity_profile


class RecommendRequest(BaseModel):
    user_id: str
    k: int = Field(default=10, ge=1, le=100)
    exclude_seen: bool = True


class SimilarItemRequest(BaseModel):
    item_id: str
    k: int = Field(default=10, ge=1, le=100)


class SimilarUserRequest(BaseModel):
    user_id: str
    k: int = Field(default=10, ge=1, le=100)


class ColdStartRequest(BaseModel):
    k: int = Field(default=10, ge=1, le=100)
    category: str | None = None
    brand: str | None = None


def load_artifact(path: str | Path = "models/benchmark.joblib") -> dict[str, Any]:
    artifact_path = Path(path)
    if not artifact_path.exists():
        raise FileNotFoundError("Run `python -m src.pipeline` before starting the API.")
    return joblib.load(artifact_path)


app = FastAPI(title="Recommendation System Benchmark API", version="1.0.0")
STATE: dict[str, Any] = {}


@app.on_event("startup")
def startup() -> None:
    try:
        STATE["artifact"] = load_artifact()
    except FileNotFoundError:
        STATE["artifact"] = None


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_loaded": STATE.get("artifact") is not None}


@app.get("/metrics")
def metrics():
    return metrics_response()


@app.post("/recommend")
def recommend(request: RecommendRequest) -> dict[str, Any]:
    artifact = STATE.get("artifact") or load_artifact()
    model = artifact["best_model"]
    recs = model.recommend(request.user_id, k=request.k, exclude_seen=request.exclude_seen)
    if not recs:
        recs = artifact["fallback_model"].recommend(request.user_id, k=request.k, exclude_seen=False)
    record_recommendation(artifact["best_model_name"], len(recs))
    explanations = [
        explain_recommendation(request.user_id, str(rec["item_id"]), artifact["train"], artifact["schema"])
        for rec in recs[: min(3, len(recs))]
    ]
    return {"user_id": request.user_id, "model": artifact["best_model_name"], "recommendations": recs, "explanations": explanations}


@app.post("/similar-items")
def similar_items(request: SimilarItemRequest) -> dict[str, Any]:
    artifact = STATE.get("artifact") or load_artifact()
    model = artifact["best_model"]
    items = model.similar_items(request.item_id, k=request.k)
    return {"item_id": request.item_id, "similar_items": items}


@app.post("/similar-users")
def similar_users(request: SimilarUserRequest) -> dict[str, Any]:
    artifact = STATE.get("artifact") or load_artifact()
    model = artifact["best_model"]
    users = model.similar_users(request.user_id, k=request.k)
    return {"user_id": request.user_id, "similar_users": users}


@app.post("/cold-start")
def cold_start(request: ColdStartRequest) -> dict[str, Any]:
    artifact = STATE.get("artifact") or load_artifact()
    recs = cold_start_recommendations(artifact["train"], artifact["schema"], k=request.k, category=request.category, brand=request.brand)
    return {"strategy": "metadata_popularity", "recommendations": recs}


@app.get("/profile/{user_id}")
def profile(user_id: str) -> dict[str, Any]:
    artifact = STATE.get("artifact") or load_artifact()
    return user_affinity_profile(user_id, artifact["train"], artifact["schema"])
