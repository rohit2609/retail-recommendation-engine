# Recommendation System Benchmark

A modular, executable recommendation platform benchmark for candidate generation, retrieval, ranking, personalization, re-ranking, cold start handling, explainability, offline evaluation, API deployment, and monitoring.

The project is designed to look like a production recommendation platform instead of a single collaborative filtering notebook. It supports CSV, Parquet, JSON, and JSONL files in `data/`, with schema inference and overrides in `configs/config.yaml`. If `data/` is empty, the pipeline creates a synthetic retail interaction dataset so the repository remains fully runnable.

## Architecture

```mermaid
flowchart LR
    Data[data/] --> Ingestion[Ingestion and Schema Detection]
    Ingestion --> Quality[Data Quality Report]
    Ingestion --> Prep[Preprocessing and Feature Engineering]
    Prep --> Retrieval[Candidate Generation]
    Retrieval --> Rank[Learning-to-Rank]
    Rank --> Rerank[Diversity and Business Re-ranking]
    Rerank --> Eval[Offline Evaluation]
    Rerank --> API[FastAPI Serving]
    API --> Monitoring[Prometheus and Grafana]
```

## Implemented Capabilities

- Candidate generation: popularity, recently popular, item KNN, user KNN, matrix factorization, ALS-compatible SVD, Neural CF, two-tower retrieval, LightFM-compatible hybrid fallback, sequential baseline.
- Retrieval methods: collaborative similarity, embedding retrieval, optional FAISS wrapper.
- Ranking: LightGBM Ranker, XGBoost Ranker, or sklearn fallback with feature importances.
- Personalization: category, brand, price, recency, frequency, time-of-day, and anonymous fallback profiles.
- Re-ranking: diversity penalty, category balancing hooks, freshness/business-rule extension points.
- Cold start: metadata-filtered popularity for anonymous users and new items.
- Evaluation: Precision@K, Recall@K, MAP@K, MRR, NDCG@K, Hit Rate, Coverage, Novelty, Personalization, Catalog Coverage, Average Popularity, Intra-list Diversity placeholder.
- Explainability: recommendation reasons from similar products, user history, metadata affinity, and ranker feature importance.
- Monitoring: Prometheus counters/histograms for API serving.
- Deployment: local, Docker, Docker Compose, Kubernetes, Azure Container Apps, AWS ECS, Google Cloud Run.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline
uvicorn src.api.main:app --reload
```

Open:

- API docs: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`
- Prometheus metrics: `http://127.0.0.1:8000/metrics`

## Data

Place one or more `.csv`, `.parquet`, `.json`, or `.jsonl` files in `data/`.

Supported fields are automatically detected:

- user ID
- item ID
- timestamp
- rating
- implicit feedback event
- product metadata
- user metadata
- category
- brand
- price
- session ID

Override detection in `configs/config.yaml`.

## End-to-End Run

```bash
python -m src.pipeline
```

Outputs:

- `outputs/data_quality_report.json`
- `outputs/user_features.csv`
- `outputs/item_features.csv`
- `outputs/model_benchmark.csv`
- `outputs/model_benchmark.json`
- `outputs/sample_recommendations.json`
- `outputs/sample_explanation.json`
- `outputs/cold_start_recommendations.json`
- `outputs/*dashboard.html`
- `models/benchmark.joblib`

## Notebook

Execute the notebook:

```bash
jupyter nbconvert --to notebook --execute notebooks/End_to_End_Recommendation_System.ipynb --inplace
```

The notebook explains the recommendation system concepts and calls the same production modules used by the API.

## API Examples

```bash
curl -X POST http://127.0.0.1:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{"user_id": "u0001", "k": 10}'
```

```bash
curl -X POST http://127.0.0.1:8000/cold-start \
  -H 'Content-Type: application/json' \
  -d '{"category": "grocery", "k": 10}'
```

## Testing

```bash
pytest
```

## Production Notes

This repository includes executable classical, neural, and hybrid baselines. Some advanced systems are represented by optional adapters or extensible design points because production implementations usually depend on managed infrastructure:

- FAISS/Qdrant/Milvus vector search
- MLflow model registry
- Redis online feature cache
- OpenTelemetry tracing
- online A/B testing and counterfactual evaluation
- streaming feature updates
- sponsored-content policy engines

The code is structured so these systems can be added behind the existing retrieval, ranking, and monitoring interfaces.
