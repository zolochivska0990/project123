from fastapi.testclient import TestClient
from api.main import app
from api.model_service import ModelService
from api import config

def test_api_train_single_batch(tmp_path):
    app.state.model_service = ModelService(tmp_path/"model.joblib", tmp_path/"meta.json", config.DATA_PATH)
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.post("/predict", json={
        "area_sqm":65,"bedrooms":2,"bathrooms":1,"city":"Lviv","property_type":"apartment",
        "building_age":10,"distance_center_km":3,"floor":5
    }).status_code == 409
    trained = client.post("/train", json={"n_estimators":30,"random_state":42})
    assert trained.status_code == 200, trained.text
    prop = {"area_sqm":65,"bedrooms":2,"bathrooms":1,"city":"Lviv","property_type":"apartment",
        "building_age":10,"distance_center_km":3,"floor":5}
    assert client.post("/predict", json=prop).status_code == 200
    batch = client.post("/predict/batch", json={"properties":[prop,prop]})
    assert batch.status_code == 200 and batch.json()["count"] == 2
    assert client.get("/model/info").json()["model_available"] is True
