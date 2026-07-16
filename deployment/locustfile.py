from locust import HttpUser, between, task


class RecommendationUser(HttpUser):
    wait_time = between(0.2, 1.0)

    @task
    def recommend(self) -> None:
        self.client.post("/recommend", json={"user_id": "u0001", "k": 10})
