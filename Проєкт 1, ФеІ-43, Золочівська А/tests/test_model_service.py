import pandas as pd
from api.model_service import ModelService, ModelNotReadyError
from api import config

def test_train_and_predict(tmp_path):
    svc = ModelService(tmp_path/"model.joblib", tmp_path/"meta.json", config.DATA_PATH)
    meta = svc.train(n_estimators=30)
    assert meta["metrics"]["r2"] > -1
    row = pd.read_csv(config.DATA_PATH).iloc[0][config.FEATURES].to_dict()
    assert svc.predict([row])[0] > 0
    restored = ModelService(tmp_path/"model.joblib", tmp_path/"meta.json", config.DATA_PATH)
    assert restored.pipeline is not None

def test_predict_requires_model(tmp_path):
    svc = ModelService(tmp_path/"missing.joblib", tmp_path/"meta.json", config.DATA_PATH)
    try:
        svc.predict([{}])
        assert False, "expected ModelNotReadyError"
    except ModelNotReadyError:
        pass
