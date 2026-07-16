# API Documentation

Start the service:

```bash
uvicorn src.api.main:app --reload
```

Endpoints:

- `POST /recommend`
- `POST /similar-items`
- `POST /similar-users`
- `POST /cold-start`
- `GET /metrics`
- `GET /health`

FastAPI also exposes OpenAPI at `/docs`.
