from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_invalid_age_rejected():
    response = client.post("/predict", json={
        "age": 12, "annual_income": 30000, "loan_amount": 10000,
        "employment_years": 2, "debt_to_income": 0.3,
        "credit_history_years": 4, "previous_defaults": 0,
        "employment_type": "employed", "home_ownership": "rent"
    })
    assert response.status_code == 422
