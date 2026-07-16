from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


class ANNIndex:
    """Approximate-nearest-neighbor wrapper using FAISS when available, sklearn otherwise."""

    def __init__(self) -> None:
        self.ids: list[str] = []
        self.index = None
        self.backend = "sklearn"

    def fit(self, ids: list[str], vectors: np.ndarray) -> "ANNIndex":
        self.ids = ids
        vectors = vectors.astype("float32")
        try:
            import faiss

            self.backend = "faiss"
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            faiss.normalize_L2(vectors)
            self.index.add(vectors)
        except Exception:
            self.backend = "sklearn"
            self.index = NearestNeighbors(metric="cosine").fit(vectors)
        return self

    def search(self, vector: np.ndarray, k: int = 10) -> list[dict[str, float | str]]:
        if self.index is None:
            return []
        query = vector.reshape(1, -1).astype("float32")
        if self.backend == "faiss":
            import faiss

            faiss.normalize_L2(query)
            scores, indices = self.index.search(query, k)
            return [{"id": self.ids[int(idx)], "score": float(score)} for idx, score in zip(indices[0], scores[0]) if idx >= 0]
        distances, indices = self.index.kneighbors(query, n_neighbors=min(k, len(self.ids)))
        return [{"id": self.ids[int(idx)], "score": float(1.0 - dist)} for idx, dist in zip(indices[0], distances[0])]
