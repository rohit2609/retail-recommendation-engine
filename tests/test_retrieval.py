from __future__ import annotations

from src.ingestion.loader import generate_demo_dataset
from src.ingestion.schema import infer_schema
from src.preprocessing.processor import preprocess_interactions, temporal_train_test_split
from src.retrieval import ItemKNNRecommender, MatrixFactorizationRecommender, PopularityRecommender


CONFIG = {
    "preprocessing": {
        "min_user_interactions": 1,
        "min_item_interactions": 1,
        "implicit_event_weights": {"view": 1.0, "click": 2.0, "add_to_cart": 4.0, "purchase": 8.0},
        "test_size": 0.2,
    }
}


def test_retrievers_return_recommendations() -> None:
    df = generate_demo_dataset(n_users=20, n_items=40, n_events=400, seed=9)
    schema = infer_schema(df, {})
    data = preprocess_interactions(df, schema, CONFIG)
    train, _ = temporal_train_test_split(data, 0.2)
    user_id = str(train[schema.user_id].iloc[0])
    models = [
        PopularityRecommender(),
        ItemKNNRecommender(),
        MatrixFactorizationRecommender(n_factors=8),
    ]
    for model in models:
        model.fit(train, data)
        recs = model.recommend(user_id, k=5)
        assert len(recs) > 0
        assert {"item_id", "score", "model"}.issubset(recs[0])
