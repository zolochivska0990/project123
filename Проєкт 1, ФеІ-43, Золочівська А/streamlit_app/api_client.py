"""HTTP-only client for the FastAPI microservice."""
import os
import requests

API_URL = os.getenv("REAL_ESTATE_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = float(os.getenv("API_TIMEOUT_SECONDS", "15"))

class APIClientError(RuntimeError):
    """Readable API/network error for the Streamlit UI."""

class APIClient:
    def __init__(self, base_url: str = API_URL, timeout: float = TIMEOUT) -> None:
        self.base_url, self.timeout = base_url.rstrip("/"), timeout

    def _request(self, method: str, path: str, **kwargs):
        try:
            response = requests.request(method, self.base_url + path, timeout=self.timeout, **kwargs)
            if not response.ok:
                try:
                    detail = response.json().get("detail", response.text)
                except ValueError:
                    detail = response.text
                raise APIClientError(f"API returned {response.status_code}: {detail}")
            return response.json()
        except requests.RequestException as exc:
            raise APIClientError(f"Cannot reach API at {self.base_url}. Start FastAPI and try again. ({exc})") from exc

    def health(self): return self._request("GET", "/health")
    def train(self, payload): return self._request("POST", "/train", json=payload)
    def predict(self, payload): return self._request("POST", "/predict", json=payload)
    def predict_batch(self, payload): return self._request("POST", "/predict/batch", json={"properties": payload})
    def model_info(self): return self._request("GET", "/model/info")
