"""Training, persistence and inference for the real-estate regression model."""
from __future__ import annotations
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from . import config

logger = logging.getLogger(__name__)

class ModelNotReadyError(RuntimeError):
    """Raised when inference is requested before a trained model is available."""

class ModelService:
    """Owns the persisted sklearn pipeline and its training metadata."""

    def __init__(self, model_path: Path = config.MODEL_PATH,
                 metadata_path: Path = config.METADATA_PATH,
                 data_path: Path = config.DATA_PATH) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.data_path = Path(data_path)
        self.pipeline: Pipeline | None = None
        self.metadata: dict[str, Any] | None = None
        self._load_if_present()

    def _load_if_present(self) -> None:
        if self.model_path.is_file():
            try:
                self.pipeline = joblib.load(self.model_path)
                self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8")) if self.metadata_path.exists() else {}
                logger.info("Loaded trained model from %s", self.model_path)
            except Exception:
                logger.exception("Could not load persisted model")
                self.pipeline = None
                self.metadata = None

    def _build_pipeline(self, n_estimators: int, random_state: int) -> Pipeline:
        numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
        categorical = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        prep = ColumnTransformer([
            ("numeric", numeric, config.NUMERIC_FEATURES),
            ("categorical", categorical, config.CATEGORICAL_FEATURES),
        ])
        return Pipeline([
            ("preprocessor", prep),
            ("regressor", RandomForestRegressor(
                n_estimators=n_estimators, random_state=random_state,
                n_jobs=-1, min_samples_leaf=2
            )),
        ])

    def train(self, test_size: float = 0.2, n_estimators: int = 250,
              random_state: int = config.RANDOM_STATE) -> dict[str, Any]:
        """Train, evaluate and persist the complete preprocessing/model pipeline."""
        if not self.data_path.is_file():
            raise FileNotFoundError(f"Dataset not found: {self.data_path}")
        frame = pd.read_csv(self.data_path)
        required = config.FEATURES + [config.TARGET_COLUMN]
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}")
        frame = frame[required].copy()
        frame[config.TARGET_COLUMN] = pd.to_numeric(frame[config.TARGET_COLUMN], errors="coerce")
        frame = frame.dropna(subset=[config.TARGET_COLUMN])
        if len(frame) < 20:
            raise ValueError("At least 20 rows with a valid target are required for training")
        X = frame[config.FEATURES]
        y = frame[config.TARGET_COLUMN]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        candidate = self._build_pipeline(n_estimators, random_state)
        candidate.fit(X_train, y_train)
        predictions = candidate.predict(X_test)
        metrics = {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "r2": float(r2_score(y_test, predictions)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        }
        trained_at = datetime.now(timezone.utc).isoformat()
        metadata = {
            "trained_at": trained_at, "model_type": "RandomForestRegressor",
            "n_estimators": n_estimators, "random_state": random_state,
            "test_size": test_size, "features": config.FEATURES,
            "target": config.TARGET_COLUMN, "metrics": metrics,
            "dataset": str(self.data_path),
        }
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_model = self.model_path.with_suffix(".tmp")
        tmp_meta = self.metadata_path.with_suffix(".tmp")
        joblib.dump(candidate, tmp_model)
        tmp_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        tmp_model.replace(self.model_path)
        tmp_meta.replace(self.metadata_path)
        self.pipeline, self.metadata = candidate, metadata
        logger.info("Training completed: %s", metrics)
        return metadata

    def predict(self, properties: list[dict[str, Any]]) -> list[float]:
        """Predict prices using the exact persisted training pipeline."""
        if self.pipeline is None:
            raise ModelNotReadyError("Model is not trained. Call POST /train first.")
        frame = pd.DataFrame(properties, columns=config.FEATURES)
        values = self.pipeline.predict(frame)
        logger.info("Generated %d prediction(s)", len(values))
        return [float(x) for x in values]

    def info(self) -> dict[str, Any]:
        """Return current model status and safe-to-display configuration."""
        return {
            "model_available": self.pipeline is not None,
            "model_type": "RandomForestRegressor",
            "features": config.FEATURES,
            "configuration": {"random_state_default": config.RANDOM_STATE,
                              "target": config.TARGET_COLUMN},
            "training_metadata": self.metadata,
        }
