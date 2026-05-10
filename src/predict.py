"""
============================================
predict.py — Prediction Pipeline
============================================
This module provides the prediction interface:
  1. Single prediction (from user input)
  2. Batch prediction (from CSV file)
  3. Raw input preprocessing (handles raw form data)

The pipeline loads the saved model and preprocessor,
transforms raw input to match the training format,
and returns both the predicted label and probability.
============================================
"""

import os
import numpy as np
import pandas as pd
import joblib
from src.preprocessing import (
    BINARY_COLUMNS, DEPENDENT_COLUMNS, MULTICLASS_COLUMNS,
    NUMERICAL_COLUMNS
)

# ============================================
# CONSTANTS
# ============================================
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


# ============================================
# 1. LOAD ARTIFACTS
# ============================================
def load_artifacts():
    """
    Load the trained model and preprocessor from disk.

    Returns
    -------
    tuple (model, preprocessor_dict)
    """
    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    preprocessor_path = os.path.join(MODELS_DIR, "preprocessor.joblib")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found at: {model_path}")
    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(f"Preprocessor not found at: {preprocessor_path}")

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)

    return model, preprocessor


# ============================================
# 2. PREPROCESS RAW INPUT
# ============================================
def preprocess_input(raw_input: dict, preprocessor: dict) -> pd.DataFrame:
    """
    Transform raw user input into the format expected by the model.

    This function replicates the exact same transformations applied
    during training (encoding, scaling, feature engineering) to ensure
    the model receives data in the same format it was trained on.

    Parameters
    ----------
    raw_input : dict
        Raw key-value pairs from the user form. Example:
        {
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "tenure": 12,
            "MonthlyCharges": 79.85,
            ...
        }
    preprocessor : dict
        Contains 'scaler' and 'feature_columns'.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame ready for model.predict().
    """
    df = pd.DataFrame([raw_input])

    # --- Ensure numeric types (form data arrives as strings) ---
    for col in ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # --- Fix TotalCharges if missing or zero ---
    if "TotalCharges" not in df.columns or df["TotalCharges"].iloc[0] == 0:
        df["TotalCharges"] = df["MonthlyCharges"] * df["tenure"]
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    # --- Encode binary columns ---
    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    binary_cols_no_churn = [c for c in BINARY_COLUMNS if c != "Churn"]
    for col in binary_cols_no_churn:
        if col in df.columns and pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].map(binary_map).fillna(0).astype(int)

    # --- Handle dependent service columns ---
    for col in DEPENDENT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].replace({
                "No internet service": "No",
                "No phone service": "No"
            })
            if pd.api.types.is_string_dtype(df[col]):
                df[col] = df[col].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

    # --- One-hot encode multi-class columns ---
    df = pd.get_dummies(df, columns=[c for c in MULTICLASS_COLUMNS if c in df.columns], drop_first=True, dtype=int)

    # --- Feature Engineering (must match training) ---
    # AvgMonthlySpend
    if "tenure" in df.columns and "TotalCharges" in df.columns:
        df["AvgMonthlySpend"] = df["TotalCharges"].astype(float) / (df["tenure"].astype(float) + 1)

    # IsLongTermCustomer
    if "tenure" in df.columns:
        df["IsLongTermCustomer"] = (df["tenure"].astype(float) > 24).astype(int)

    # ServiceCount
    service_cols = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    service_sum = 0
    for c in service_cols:
        if c in df.columns:
            service_sum = service_sum + df[c].astype(int)
    df["ServiceCount"] = service_sum

    # HasHighValueContract
    if "Contract_One year" in df.columns or "Contract_Two year" in df.columns:
        df["HasHighValueContract"] = (
            df.get("Contract_One year", pd.Series([0])).astype(int) | df.get("Contract_Two year", pd.Series([0])).astype(int)
        ).astype(int)
    else:
        df["HasHighValueContract"] = 0

    # ChargesPerService
    df["ChargesPerService"] = df["MonthlyCharges"].astype(float) / (df["ServiceCount"].astype(float) + 1)

    # --- Align columns with training data ---
    feature_columns = preprocessor["feature_columns"]
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0  # Add missing dummy columns as 0

    df = df[feature_columns]  # Ensure correct column order

    # --- Scale numerical features ---
    scaler = preprocessor["scaler"]
    cols_to_scale = [c for c in NUMERICAL_COLUMNS if c in df.columns]
    if cols_to_scale:
        df[cols_to_scale] = scaler.transform(df[cols_to_scale])

    return df


# ============================================
# 3. SINGLE PREDICTION
# ============================================
def predict_single(raw_input: dict) -> dict:
    """
    Make a churn prediction for a single customer.

    Parameters
    ----------
    raw_input : dict
        Raw customer data (from web form or API).

    Returns
    -------
    dict with keys:
        prediction (str): "Churn" or "No Churn"
        probability (float): Probability of churn (0-1)
        risk_level (str): "Low", "Medium", or "High"
        confidence (float): Model confidence percentage
    """
    model, preprocessor = load_artifacts()
    processed = preprocess_input(raw_input, preprocessor)

    # Predict
    prediction = model.predict(processed)[0]
    probability = model.predict_proba(processed)[0]

    churn_prob = probability[1]  # Probability of class 1 (Churn)
    no_churn_prob = probability[0]

    # Determine risk level
    if churn_prob < 0.3:
        risk_level = "Low"
    elif churn_prob < 0.6:
        risk_level = "Medium"
    else:
        risk_level = "High"

    result = {
        "prediction": "Churn" if prediction == 1 else "No Churn",
        "probability": round(float(churn_prob), 4),
        "risk_level": risk_level,
        "confidence": round(float(max(churn_prob, no_churn_prob)) * 100, 1),
    }

    return result


# ============================================
# 4. BATCH PREDICTION
# ============================================
def predict_batch(csv_path: str) -> pd.DataFrame:
    """
    Make churn predictions for multiple customers from a CSV file.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file with customer data.

    Returns
    -------
    pd.DataFrame
        Original data with added columns:
        Prediction, ChurnProbability, RiskLevel
    """
    model, preprocessor = load_artifacts()

    # Load batch data
    df_raw = pd.read_csv(csv_path)
    results = []

    for _, row in df_raw.iterrows():
        raw_input = row.to_dict()
        # Remove customerID if present
        raw_input.pop("customerID", None)
        raw_input.pop("Churn", None)

        try:
            processed = preprocess_input(raw_input, preprocessor)
            pred = model.predict(processed)[0]
            prob = model.predict_proba(processed)[0][1]

            results.append({
                "Prediction": "Churn" if pred == 1 else "No Churn",
                "ChurnProbability": round(float(prob), 4),
                "RiskLevel": "High" if prob >= 0.6 else ("Medium" if prob >= 0.3 else "Low"),
            })
        except Exception as e:
            results.append({
                "Prediction": "Error",
                "ChurnProbability": 0.0,
                "RiskLevel": f"Error: {str(e)}",
            })

    results_df = pd.DataFrame(results)
    output = pd.concat([df_raw, results_df], axis=1)

    return output
