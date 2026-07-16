from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.preprocessing.processor import InteractionData
from .matrix_factorization import MatrixFactorizationRecommender

LOGGER = logging.getLogger(__name__)


class NeuralCFRecommender(MatrixFactorizationRecommender):
    name = "neural_cf"

    def __init__(self, embedding_dim: int = 32, epochs: int = 2, random_state: int = 42) -> None:
        super().__init__(n_factors=embedding_dim, algorithm="neumf_fallback", random_state=random_state)
        self.epochs = epochs

    def fit(self, train: pd.DataFrame, data: InteractionData) -> "NeuralCFRecommender":
        try:
            import torch
            from torch import nn
        except Exception:
            LOGGER.warning("PyTorch is unavailable; NeuralCF uses SVD fallback embeddings.")
            return super().fit(train, data)

        self.data = data
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_users, n_items = len(data.user_to_idx), len(data.item_to_idx)

        class NeuMF(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                dim = self_dim
                self.user = nn.Embedding(n_users, dim)
                self.item = nn.Embedding(n_items, dim)
                self.mlp = nn.Sequential(nn.Linear(dim * 2, 64), nn.ReLU(), nn.Linear(64, 1))

            def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
                user_vec = self.user(users)
                item_vec = self.item(items)
                return self.mlp(torch.cat([user_vec, item_vec], dim=1)).squeeze(1)

        self_dim = self.n_factors
        model = NeuMF().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = torch.nn.MSELoss()
        users = torch.tensor(train["user_idx"].to_numpy(), dtype=torch.long, device=device)
        items = torch.tensor(train["item_idx"].to_numpy(), dtype=torch.long, device=device)
        targets = torch.tensor(train["target"].to_numpy(), dtype=torch.float32, device=device)
        for _ in range(max(1, self.epochs)):
            optimizer.zero_grad()
            loss = loss_fn(model(users, items), targets)
            loss.backward()
            optimizer.step()
        self.user_factors = model.user.weight.detach().cpu().numpy()
        self.item_factors = model.item.weight.detach().cpu().numpy()
        self.user_seen = train.groupby(data.schema.user_id)[data.schema.item_id].agg(lambda s: set(s.astype(str))).to_dict()
        return self


class TwoTowerRecommender(NeuralCFRecommender):
    name = "two_tower"

    def recommend(self, user_id: str, k: int = 10, exclude_seen: bool = True) -> list[dict[str, float | str]]:
        recs = super().recommend(user_id, k=k, exclude_seen=exclude_seen)
        for rec in recs:
            rec["model"] = self.name
        return recs

    def embedding_index(self) -> np.ndarray | None:
        return self.item_factors
