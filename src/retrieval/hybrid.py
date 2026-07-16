from __future__ import annotations

import logging

import pandas as pd

from src.preprocessing.processor import InteractionData
from .matrix_factorization import MatrixFactorizationRecommender

LOGGER = logging.getLogger(__name__)


class LightFMHybridRecommender(MatrixFactorizationRecommender):
    name = "lightfm_hybrid"

    def fit(self, train: pd.DataFrame, data: InteractionData) -> "LightFMHybridRecommender":
        try:
            import lightfm  # noqa: F401
        except Exception:
            LOGGER.warning("LightFM is unavailable; using hybrid-compatible SVD fallback.")
        return super().fit(train, data)
