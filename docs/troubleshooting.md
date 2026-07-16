# Troubleshooting

- `Could not infer user_id and item_id`: set explicit column names in `configs/config.yaml`.
- `Run python -m src.pipeline before starting the API`: train and save `models/benchmark.joblib`.
- Optional dependency failures: the code falls back to sklearn/SVD implementations when FAISS, LightGBM, XGBoost, LightFM, SHAP, or PyTorch are unavailable.
- Empty recommendations: lower `min_user_interactions` and `min_item_interactions`, or verify that the evaluation users have enough historical interactions.
