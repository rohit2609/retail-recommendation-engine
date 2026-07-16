from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.responses import Response

REQUEST_LATENCY = Histogram("recommendation_request_latency_seconds", "Recommendation API latency", ["endpoint"])
RECOMMENDATION_COUNTER = Counter("recommendations_served_total", "Recommendations served", ["model"])
API_ERRORS = Counter("recommendation_api_errors_total", "API errors", ["endpoint"])


def record_recommendation(model: str, count: int) -> None:
    RECOMMENDATION_COUNTER.labels(model=model).inc(count)


def metrics_response() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
