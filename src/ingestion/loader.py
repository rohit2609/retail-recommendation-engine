from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


def _read_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() in {".json", ".jsonl"}:
        return pd.read_json(path, lines=path.suffix.lower() == ".jsonl")
    raise ValueError(f"Unsupported data format: {path}")


def generate_demo_dataset(n_users: int = 250, n_items: int = 500, n_events: int = 8000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    users = [f"u{idx:04d}" for idx in range(n_users)]
    items = [f"i{idx:05d}" for idx in range(n_items)]
    categories = np.array(["grocery", "beauty", "electronics", "home", "fashion", "fresh", "baby"])
    brands = np.array(["Carrefour", "Nestle", "Samsung", "Pampers", "L'Oreal", "Apple", "Unilever", "Private Label"])
    item_meta = pd.DataFrame(
        {
            "item_id": items,
            "category": rng.choice(categories, n_items),
            "brand": rng.choice(brands, n_items),
            "price": np.round(rng.lognormal(mean=3.0, sigma=0.7, size=n_items), 2),
            "inventory": rng.integers(0, 500, n_items),
        }
    )
    user_pref = rng.choice(categories, n_users)
    item_by_category = {cat: item_meta[item_meta["category"] == cat]["item_id"].to_numpy() for cat in categories}
    rows = []
    start = np.datetime64("2025-01-01")
    event_types = np.array(["view", "click", "add_to_cart", "purchase"])
    event_probs = np.array([0.58, 0.28, 0.09, 0.05])
    for event_idx in range(n_events):
        user_pos = int(rng.integers(0, n_users))
        preferred = user_pref[user_pos]
        if rng.random() < 0.7 and len(item_by_category[preferred]) > 0:
            item = str(rng.choice(item_by_category[preferred]))
        else:
            item = str(rng.choice(items))
        event_type = str(rng.choice(event_types, p=event_probs))
        rows.append(
            {
                "user_id": users[user_pos],
                "item_id": item,
                "timestamp": start + np.timedelta64(int(rng.integers(0, 365)), "D"),
                "event_type": event_type,
                "rating": {"view": 1, "click": 2, "add_to_cart": 4, "purchase": 5}[event_type],
                "session_id": f"s{int(event_idx / 5):06d}",
                "device": str(rng.choice(["ios", "android", "web"], p=[0.35, 0.45, 0.20])),
                "location": str(rng.choice(["Dubai", "Abu Dhabi", "Sharjah", "Riyadh", "Jeddah"])),
            }
        )
    return pd.DataFrame(rows).merge(item_meta, on="item_id", how="left")


def load_interactions(data_dir: Path, seed: int = 42) -> pd.DataFrame:
    data_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        path
        for path in data_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".csv", ".parquet", ".pq", ".json", ".jsonl"}
    )
    if not files:
        LOGGER.warning("No input data found in %s. Using generated demo retail dataset.", data_dir)
        return generate_demo_dataset(seed=seed)
    frames = [_read_file(path) for path in files]
    return pd.concat(frames, ignore_index=True, sort=False)
