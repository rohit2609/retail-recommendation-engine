# Cloud Deployment

## Azure Container Apps

```bash
az containerapp up \
  --name recommender-api \
  --resource-group recommender-rg \
  --source . \
  --ingress external \
  --target-port 8000
```

## AWS ECS

Build and push the Docker image to ECR, then create an ECS service with port `8000`, `/health` as the health check, and CPU/memory sized from benchmark latency.

## Google Cloud Run

```bash
gcloud run deploy recommender-api \
  --source . \
  --port 8000 \
  --allow-unauthenticated
```
