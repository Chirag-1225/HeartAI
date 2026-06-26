import json
import os
import pickle

from flask import Flask, jsonify, render_template, request, send_file

from src.preprocessing import FORM_FIELDS, make_input_dataframe

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "reports", "metrics.json")
REPORT_PATH = os.path.join(BASE_DIR, "reports", "training_report.pdf")

app = Flask(__name__)


def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return {}
    with open(METRICS_PATH, "r") as f:
        return json.load(f)


@app.route("/")
def home():
    return render_template("index.html", metrics=load_metrics())


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", metrics=load_metrics())


@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    result = None
    if request.method == "POST":
        result = run_prediction(request.form.to_dict())
    return render_template("predict.html", fields=FORM_FIELDS, result=result)


@app.route("/api/predict", methods=["POST"])
def predict_api():
    data = request.get_json(silent=True) or {}
    result = run_prediction(data)
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result)


@app.route("/metrics")
def metrics_api():
    return jsonify(load_metrics())


@app.route("/health")
def health():
    model_exists = os.path.exists(MODEL_PATH)
    return jsonify({
        "status": "healthy" if model_exists else "model_not_trained",
        "service": "heart-disease-ai-dashboard",
        "model_loaded": model_exists,
    })


@app.route("/report")
def download_report():
    if not os.path.exists(REPORT_PATH):
        return "Report not found. Run python train.py first.", 404
    return send_file(REPORT_PATH, as_attachment=True)


def run_prediction(input_data):
    try:
        model = load_model()
        if model is None:
            return {"error": "Model not found. Please run python train.py first."}
        df = make_input_dataframe(input_data)
        prediction = int(model.predict(df)[0])
        probability = float(model.predict_proba(df)[0][1])
        risk_level = "High Risk" if prediction == 1 else "Low Risk"
        return {
            "prediction": prediction,
            "probability": round(probability * 100, 2),
            "risk_level": risk_level,
            "message": "Heart disease risk detected" if prediction == 1 else "Heart disease risk is low",
        }
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
