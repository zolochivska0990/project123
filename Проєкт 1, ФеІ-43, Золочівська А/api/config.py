"""Application configuration and project-relative paths."""
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.getenv("DATA_PATH", PROJECT_ROOT / "data" / "properties.csv")).expanduser()
MODEL_DIR = Path(os.getenv("MODEL_DIR", PROJECT_ROOT / "models")).expanduser()
MODEL_PATH = MODEL_DIR / "random_forest_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
TARGET_COLUMN = os.getenv("TARGET_COLUMN", "price")
NUMERIC_FEATURES = ["area_sqm", "bedrooms", "bathrooms", "building_age", "distance_center_km", "floor"]
CATEGORICAL_FEATURES = ["city", "property_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
