# Configuration Guide

Edit `configs/config.yaml` to override schema columns, paths, model hyperparameters, ranking configuration, and re-ranking settings.

The schema section supports explicit overrides:

```yaml
schema:
  user_id: customer_id
  item_id: sku
  timestamp: event_timestamp
  rating: rating
  event_type: event_type
  category: category
  brand: brand
  price: price
  session_id: session_id
```

If a field is null, the loader attempts to infer it from common production aliases.
