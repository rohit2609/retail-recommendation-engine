from __future__ import annotations

from pathlib import Path

from src.ingestion.loader import generate_demo_dataset
from src.ingestion.schema import infer_schema
from src.ingestion.validation import build_quality_report


def test_schema_inference_and_quality_report() -> None:
    df = generate_demo_dataset(n_users=10, n_items=20, n_events=100, seed=7)
    schema = infer_schema(df, {})
    report = build_quality_report(df, schema)
    assert schema.user_id == "user_id"
    assert schema.item_id == "item_id"
    assert report["row_count"] == 100
    assert report["unique_users"] > 0
    assert report["interaction_density"] > 0
