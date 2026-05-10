"""
============================================
app.py — Flask Web Application
============================================
This is the main web server for the Customer Churn Prediction System.

Routes:
  GET  /           — Home page with prediction form
  POST /predict    — Process form and show prediction result
  GET  /dashboard  — EDA visualizations dashboard
  GET  /batch      — Batch prediction page (CSV upload)
  POST /batch      — Process CSV and show batch results
  POST /api/predict — JSON API endpoint for programmatic access

Usage:
  python app.py

The server will start on http://localhost:5000
============================================
"""

import os
import sys
import json
import traceback
from flask import Flask, render_template, request, jsonify, send_from_directory

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.predict import predict_single, predict_batch

# ============================================
# APP CONFIGURATION
# ============================================
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max upload
app.config["UPLOAD_FOLDER"] = os.path.join(PROJECT_ROOT, "data", "uploads")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Directory where EDA/evaluation plots are stored
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")


# ============================================
# HELPER: Form data to raw input dict
# ============================================
def form_to_raw_input(form) -> dict:
    """
    Convert Flask form data to the raw input dictionary
    expected by the prediction pipeline.
    """
    raw = {
        "gender": form.get("gender", "Male"),
        "SeniorCitizen": int(form.get("SeniorCitizen", 0)),
        "Partner": form.get("Partner", "No"),
        "Dependents": form.get("Dependents", "No"),
        "tenure": int(form.get("tenure", 1)),
        "PhoneService": form.get("PhoneService", "Yes"),
        "MultipleLines": form.get("MultipleLines", "No"),
        "InternetService": form.get("InternetService", "DSL"),
        "OnlineSecurity": form.get("OnlineSecurity", "No"),
        "OnlineBackup": form.get("OnlineBackup", "No"),
        "DeviceProtection": form.get("DeviceProtection", "No"),
        "TechSupport": form.get("TechSupport", "No"),
        "StreamingTV": form.get("StreamingTV", "No"),
        "StreamingMovies": form.get("StreamingMovies", "No"),
        "Contract": form.get("Contract", "Month-to-month"),
        "PaperlessBilling": form.get("PaperlessBilling", "No"),
        "PaymentMethod": form.get("PaymentMethod", "Electronic check"),
        "MonthlyCharges": float(form.get("MonthlyCharges", 50.0)),
        "TotalCharges": float(form.get("TotalCharges", 0)) if form.get("TotalCharges") else None,
    }

    # Auto-calculate TotalCharges if not provided
    if raw["TotalCharges"] is None or raw["TotalCharges"] == 0:
        raw["TotalCharges"] = raw["MonthlyCharges"] * raw["tenure"]

    return raw


# ============================================
# ROUTES
# ============================================

@app.route("/")
def home():
    """Render the home page with the prediction input form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Process the prediction form and render the result page.
    """
    try:
        raw_input = form_to_raw_input(request.form)
        result = predict_single(raw_input)

        return render_template(
            "result.html",
            prediction=result["prediction"],
            probability=result["probability"],
            risk_level=result["risk_level"],
            confidence=result["confidence"],
            input_data=raw_input,
        )

    except Exception as e:
        traceback.print_exc()
        return render_template(
            "result.html",
            prediction="Error",
            probability=0,
            risk_level="Unknown",
            confidence=0,
            error=str(e),
            input_data={},
        )


@app.route("/dashboard")
def dashboard():
    """
    Render the EDA dashboard with all generated plots.
    """
    # Get all PNG files from outputs directory
    plots = []
    if os.path.exists(OUTPUTS_DIR):
        for filename in sorted(os.listdir(OUTPUTS_DIR)):
            if filename.endswith(".png"):
                # Create a clean title from filename
                title = filename.replace(".png", "").split("_", 1)[-1].replace("_", " ").title()
                plots.append({"filename": filename, "title": title})

    return render_template("dashboard.html", plots=plots)


@app.route("/outputs/<filename>")
def serve_plot(filename):
    """Serve plot images from the outputs directory."""
    return send_from_directory(OUTPUTS_DIR, filename)


@app.route("/batch", methods=["GET", "POST"])
def batch():
    """
    Batch prediction: upload a CSV, get predictions for all rows.
    """
    if request.method == "GET":
        return render_template("batch.html", results=None)

    # Handle file upload
    if "file" not in request.files:
        return render_template("batch.html", results=None, error="No file uploaded.")

    file = request.files["file"]
    if file.filename == "":
        return render_template("batch.html", results=None, error="No file selected.")

    if not file.filename.endswith(".csv"):
        return render_template("batch.html", results=None, error="Please upload a CSV file.")

    try:
        # Save uploaded file
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], "batch_input.csv")
        file.save(filepath)

        # Run batch prediction
        results_df = predict_batch(filepath)

        # Convert to list of dicts for template rendering
        results = results_df.to_dict("records")
        columns = list(results_df.columns)

        # Summary statistics
        summary = {
            "total": len(results),
            "churn": sum(1 for r in results if r.get("Prediction") == "Churn"),
            "no_churn": sum(1 for r in results if r.get("Prediction") == "No Churn"),
        }
        summary["churn_rate"] = round(summary["churn"] / max(summary["total"], 1) * 100, 1)

        return render_template(
            "batch.html",
            results=results,
            columns=columns,
            summary=summary,
        )

    except Exception as e:
        traceback.print_exc()
        return render_template("batch.html", results=None, error=str(e))


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    REST API endpoint for programmatic predictions.

    Request body (JSON):
    {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        ...
    }

    Response (JSON):
    {
        "prediction": "Churn",
        "probability": 0.7834,
        "risk_level": "High",
        "confidence": 78.3
    }
    """
    try:
        raw_input = request.get_json()
        if not raw_input:
            return jsonify({"error": "No JSON data provided"}), 400

        result = predict_single(raw_input)
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============================================
# MAIN
# ============================================
if __name__ == "__main__":
    # Check if model exists
    model_path = os.path.join(PROJECT_ROOT, "models", "best_model.joblib")
    if not os.path.exists(model_path):
        print("⚠️  No trained model found!")
        print("   Please run 'python run_pipeline.py' first to train the model.")
        print("   Then restart this server.")
        sys.exit(1)

    print("\n" + "=" * 50)
    print("🚀 Customer Churn Prediction — Web Server")
    print("=" * 50)
    print("   📍 Home:      http://localhost:5000/")
    print("   📊 Dashboard: http://localhost:5000/dashboard")
    print("   📦 Batch:     http://localhost:5000/batch")
    print("   🔌 API:       POST http://localhost:5000/api/predict")
    print("=" * 50 + "\n")

    app.run(debug=True, host="0.0.0.0", port=5000)
