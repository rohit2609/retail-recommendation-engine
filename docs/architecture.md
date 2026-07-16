# Architecture

```mermaid
flowchart LR
    A[CSV / Parquet / JSON in data/] --> B[Schema Inference and Validation]
    B --> C[Quality Report]
    B --> D[Preprocessing]
    D --> E[Feature Engineering]
    D --> F[Candidate Generation]
    F --> F1[Popularity]
    F --> F2[Item/User KNN]
    F --> F3[Matrix Factorization]
    F --> F4[Neural CF and Two Tower]
    F --> F5[Hybrid and Sequential]
    F --> G[Learning-to-Rank]
    E --> G
    G --> H[Re-ranking]
    H --> I[Offline Evaluation]
    H --> J[Explainability]
    I --> K[Benchmark Reports]
    H --> L[FastAPI]
    L --> M[Prometheus / Grafana]
```

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI
    participant Retrieval as Candidate Generator
    participant Ranker
    participant Monitor as Prometheus
    Client->>API: POST /recommend
    API->>Retrieval: generate candidates
    Retrieval-->>API: candidate list
    API->>Ranker: score and re-rank
    Ranker-->>API: ranked recommendations
    API->>Monitor: latency and count metrics
    API-->>Client: JSON recommendations
```
