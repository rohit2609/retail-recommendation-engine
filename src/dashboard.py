from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px

from src.ingestion.schema import DatasetSchema


def create_dashboards(train: pd.DataFrame, benchmark: pd.DataFrame, schema: DatasetSchema, output_dir: Path) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    item_pop = train.groupby(schema.item_id).size().sort_values(ascending=False).head(30).reset_index(name="interactions")
    fig = px.bar(item_pop, x=schema.item_id, y="interactions", title="Top Item Popularity")
    path = output_dir / "item_popularity_dashboard.html"
    fig.write_html(path)
    paths.append(str(path))
    if schema.category:
        category = train.groupby(schema.category).size().sort_values(ascending=False).reset_index(name="interactions")
        fig = px.treemap(category, path=[schema.category], values="interactions", title="Category Engagement")
        path = output_dir / "category_dashboard.html"
        fig.write_html(path)
        paths.append(str(path))
    if not benchmark.empty:
        metric_cols = [column for column in benchmark.columns if column.startswith(("precision", "recall", "ndcg"))]
        melted = benchmark.melt(id_vars=["model"], value_vars=metric_cols, var_name="metric", value_name="value")
        fig = px.bar(melted, x="model", y="value", color="metric", barmode="group", title="Model Quality Benchmark")
        path = output_dir / "benchmark_dashboard.html"
        fig.write_html(path)
        paths.append(str(path))
    return paths
