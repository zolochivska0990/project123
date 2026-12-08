from api.main import app

def test_health_endpoint():
    client = app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json["status"] == "ok"

def test_forecast_requires_trained_model():
    client = app.test_client()
    response = client.post("/forecast", json={"horizon": 7})
    assert response.status_code in (200, 409)
