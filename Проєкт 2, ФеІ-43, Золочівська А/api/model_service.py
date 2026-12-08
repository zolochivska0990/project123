from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = Path("data/retail_sales.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "demand_model.joblib"
META_PATH = MODEL_DIR / "metrics.json"

FEATURES = [
    "promotion", "holiday", "weather_temp", "dayofweek", "month",
    "dayofyear", "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28"
]

def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "sales", "promotion", "holiday", "weather_temp"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df.sort_values("date").reset_index(drop=True)

def add_features(df):
    x = df.copy().sort_values("date").reset_index(drop=True)
    x["dayofweek"] = x["date"].dt.dayofweek
    x["month"] = x["date"].dt.month
    x["dayofyear"] = x["date"].dt.dayofyear
    for lag in (1, 7, 14, 28):
        x[f"lag_{lag}"] = x["sales"].shift(lag)
    x["rolling_mean_7"] = x["sales"].shift(1).rolling(7).mean()
    x["rolling_mean_28"] = x["sales"].shift(1).rolling(28).mean()
    return x.dropna().reset_index(drop=True)

def _prophet_frame(df):
    return df[["date", "sales", "promotion", "holiday", "weather_temp"]].rename(
        columns={"date": "ds", "sales": "y"}
    )

def train_model(data_path=DATA_PATH, n_estimators=500):
    df = load_data(data_path)
    if len(df) < 120:
        raise ValueError("At least 120 daily observations are required.")
    split = int(len(df) * 0.8)
    train_raw, test_raw = df.iloc[:split].copy(), df.iloc[split:].copy()

    prophet = Prophet(
        yearly_seasonality=True, weekly_seasonality=True,
        daily_seasonality=False, changepoint_prior_scale=0.05
    )
    for col in ["promotion", "holiday", "weather_temp"]:
        prophet.add_regressor(col)
    prophet.fit(_prophet_frame(train_raw))

    # Prophet's fitted values provide the baseline; LightGBM learns its residual pattern.
    prophet_train = prophet.predict(
        _prophet_frame(train_raw).drop(columns=["y"]).rename(columns={"ds": "ds"})
    )[["ds", "yhat"]]
    residual_raw = train_raw.merge(
        prophet_train, left_on="date", right_on="ds", how="inner"
    )
    residual_raw["residual"] = residual_raw["sales"] - residual_raw["yhat"]

    feature_train = add_features(train_raw)
    residual_train = feature_train.merge(
        residual_raw[["date", "residual"]], on="date", how="inner"
    )
    lgbm = LGBMRegressor(
        n_estimators=n_estimators, learning_rate=0.05, num_leaves=31,
        feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
        random_state=42, verbosity=-1
    )
    lgbm.fit(residual_train[FEATURES], residual_train["residual"])

    # Evaluate one-step-ahead forecasts on the chronological holdout.
    test_prophet_input = _prophet_frame(test_raw).drop(columns=["y"])
    base = prophet.predict(test_prophet_input)[["ds", "yhat"]]
    all_features = add_features(df)
    test_features = all_features[all_features["date"] >= test_raw["date"].min()]
    evaluated = test_features.merge(base, left_on="date", right_on="ds", how="inner")
    correction = lgbm.predict(evaluated[FEATURES])
    predictions = np.maximum(0, evaluated["yhat"].to_numpy() + correction)
    actual = evaluated["sales"].to_numpy()

    metrics = {
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predictions))),
        "r2": float(r2_score(actual, predictions)),
        "train_rows": int(len(train_raw)),
        "test_rows": int(len(actual)),
        "model": "Prophet + LightGBM residual correction",
        "last_date": str(df["date"].max().date())
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"prophet": prophet, "lightgbm": lgbm, "history": df}, MODEL_PATH)
    META_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics

def model_available():
    return MODEL_PATH.exists()

def get_metrics():
    if not META_PATH.exists():
        return {}
    return json.loads(META_PATH.read_text(encoding="utf-8"))

def forecast_demand(horizon=30, promotion=0, weather_temp=15.0):
    if not MODEL_PATH.exists():
        raise RuntimeError("Model is not trained. Call POST /train first.")
    bundle = joblib.load(MODEL_PATH)
    prophet, lgbm, history = bundle["prophet"], bundle["lightgbm"], bundle["history"].copy()
    horizon = int(horizon)
    if not 1 <= horizon <= 90:
        raise ValueError("horizon must be between 1 and 90 days")

    future_dates = pd.date_range(history["date"].max() + pd.Timedelta(days=1), periods=horizon)
    future = pd.DataFrame({
        "ds": future_dates,
        "promotion": int(promotion),
        "holiday": (((future_dates.month == 12) & (future_dates.day >= 20))).astype(int),
        "weather_temp": float(weather_temp)
    })
    base = prophet.predict(future)[["ds", "yhat"]]

    # Build rolling lag features recursively using prior observed/predicted demand.
    sales_history = list(history["sales"].astype(float))
    rows = []
    for i, date in enumerate(future_dates):
        idx = len(sales_history)
        def lag(k): return sales_history[-k] if len(sales_history) >= k else float(np.mean(sales_history))
        prior = np.asarray(sales_history[-28:], dtype=float)
        row = {
            "promotion": int(promotion),
            "holiday": int(future.iloc[i]["holiday"]),
            "weather_temp": float(weather_temp),
            "dayofweek": date.dayofweek, "month": date.month, "dayofyear": date.dayofyear,
            "lag_1": lag(1), "lag_7": lag(7), "lag_14": lag(14), "lag_28": lag(28),
            "rolling_mean_7": float(np.mean(prior[-7:])),
            "rolling_mean_28": float(np.mean(prior[-28:]))
        }
        rows.append(row)
        correction = float(lgbm.predict(pd.DataFrame([row], columns=FEATURES))[0])
        base_value = float(base.iloc[i]["yhat"])
        predicted = max(0.0, base_value + correction)
        sales_history.append(predicted)

    result = pd.DataFrame({
        "date": future_dates,
        "prophet_forecast": base["yhat"].to_numpy(),
        "lightgbm_correction": [
            float(lgbm.predict(pd.DataFrame([r], columns=FEATURES))[0]) for r in rows
        ],
        "predicted_sales": sales_history[-horizon:]
    })
    result["predicted_sales"] = result["predicted_sales"].round(2)
    result["prophet_forecast"] = result["prophet_forecast"].round(2)
    result["lightgbm_correction"] = result["lightgbm_correction"].round(2)
    return result
