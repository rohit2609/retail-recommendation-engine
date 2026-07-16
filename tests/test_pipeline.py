from __future__ import annotations

from pathlib import Path

from src.pipeline import run_benchmark


def test_pipeline_smoke(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    outputs_dir = tmp_path / "outputs"
    config.write_text(
        f"""
project:
  random_state: 11
paths:
  data_dir: {data_dir}
  models_dir: {models_dir}
  outputs_dir: {outputs_dir}
schema: {{}}
preprocessing:
  min_user_interactions: 1
  min_item_interactions: 1
  test_size: 0.2
  implicit_event_weights:
    view: 1.0
    click: 2.0
    add_to_cart: 4.0
    purchase: 8.0
models:
  top_k: 5
  matrix_factors: [8]
  knn_neighbors: 10
  neural:
    embedding_dim: 8
    epochs: 1
ranking:
  model: sklearn
reranking:
  diversity_lambda: 0.2
""",
        encoding="utf-8",
    )
    result = run_benchmark(config)
    assert result["best_model"]
    assert Path(result["artifact"]).exists()
    assert (outputs_dir / "model_benchmark.csv").exists()
