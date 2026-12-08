from flask import Flask, jsonify, request
from api.model_service import train_model, forecast_demand, model_available, get_metrics

app = Flask(__name__)

@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_available": model_available()})

@app.post("/train")
def train():
    body = request.get_json(silent=True) or {}
    try:
        metrics = train_model(n_estimators=int(body.get("n_estimators", 500)))
        return jsonify({"status": "trained", "metrics": metrics}), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

@app.post("/forecast")
def forecast():
    body = request.get_json(silent=True) or {}
    try:
        result = forecast_demand(
            horizon=int(body.get("horizon", 30)),
            promotion=int(body.get("promotion", 0)),
            weather_temp=float(body.get("weather_temp", 15.0))
        )
        return jsonify({"forecast": result.to_dict(orient="records")}), 200
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

@app.get("/model/info")
def model_info():
    return jsonify({
        "model_available": model_available(),
        "model_type": "Prophet + LightGBM",
        "metrics": get_metrics()
    })

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
