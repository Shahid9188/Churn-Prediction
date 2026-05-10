"""
============================================
train.py — Model Training & Hyperparameter Tuning
============================================
This module trains multiple ML models, compares their performance,
selects the best one, and fine-tunes it via hyperparameter search.

Models Trained:
  1. Logistic Regression — linear baseline, highly interpretable
  2. Decision Tree       — non-linear, visually explainable
  3. Random Forest       — ensemble of trees, robust and accurate
  4. XGBoost             — gradient boosting, state-of-the-art for tabular data
  5. Support Vector Machine (SVM) — margin-based, effective in high dimensions

Why multiple models?
  Different algorithms make different assumptions about the data.
  By training several and comparing, we find the best fit for our
  specific dataset without guessing.
============================================
"""

import os
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# ============================================
# CONSTANTS
# ============================================
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
RANDOM_STATE = 42


# ============================================
# 1. MODEL DEFINITIONS
# ============================================
def get_models() -> dict:
    """
    Return a dictionary of model name → model instance.

    Each model is initialized with sensible defaults and a fixed
    random_state for reproducibility.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
            solver="lbfgs"
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10,
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
        ),
        "SVM": SVC(
            kernel="rbf",
            probability=True,  # Needed for predict_proba and ROC
            random_state=RANDOM_STATE
        ),
    }


# ============================================
# 2. TRAIN A SINGLE MODEL
# ============================================
def train_model(model, X_train, y_train, X_test, y_test, model_name: str = "Model") -> dict:
    """
    Train a single model and evaluate it on the test set.

    Parameters
    ----------
    model : sklearn estimator
        The ML model to train.
    X_train, y_train : array-like
        Training data.
    X_test, y_test : array-like
        Test data for evaluation.
    model_name : str
        Human-readable name for logging.

    Returns
    -------
    dict with keys:
        name, model, accuracy, precision, recall, f1,
        confusion_matrix, classification_report, train_time
    """
    print(f"\n   🏋️ Training: {model_name}...")
    start = time.time()

    # Train the model
    model.fit(X_train, y_train)
    train_time = time.time() - start

    # Predict on test set
    y_pred = model.predict(X_test)

    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    # Print results
    print(f"      ✅ Accuracy:  {acc:.4f}")
    print(f"      ✅ Precision: {prec:.4f}")
    print(f"      ✅ Recall:    {rec:.4f}")
    print(f"      ✅ F1-Score:  {f1:.4f}")
    print(f"      ⏱️  Time:     {train_time:.2f}s")

    return {
        "name": model_name,
        "model": model,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm,
        "classification_report": report,
        "train_time": train_time,
    }


# ============================================
# 3. TRAIN ALL MODELS
# ============================================
def train_all_models(X_train, y_train, X_test, y_test) -> list:
    """
    Train all 5 models and return their results.

    Returns
    -------
    list of dict
        Each dict contains the model and its evaluation metrics.
    """
    print("\n" + "=" * 60)
    print("🚀 MODEL TRAINING")
    print("=" * 60)

    models = get_models()
    results = []

    for name, model in models.items():
        result = train_model(model, X_train, y_train, X_test, y_test, name)
        results.append(result)

    # Print comparison table
    print("\n" + "=" * 60)
    print("📊 MODEL COMPARISON")
    print("=" * 60)
    print(f"{'Model':<25s} {'Accuracy':>10s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s} {'Time':>8s}")
    print("-" * 75)
    for r in results:
        print(f"{r['name']:<25s} {r['accuracy']:>10.4f} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1']:>10.4f} {r['train_time']:>7.2f}s")

    return results


# ============================================
# 4. SELECT BEST MODEL
# ============================================
def select_best_model(results: list, metric: str = "f1") -> dict:
    """
    Select the best model based on a chosen metric.

    We default to F1-score because in churn prediction, we care about
    BOTH precision (avoiding false alarms) and recall (catching actual
    churners). F1 balances these two concerns.

    Parameters
    ----------
    results : list of dict
        Results from train_all_models().
    metric : str
        Metric to rank models by (default: 'f1').

    Returns
    -------
    dict
        The result dict for the best model.
    """
    best = max(results, key=lambda x: x[metric])
    print(f"\n🏆 Best model (by {metric}): {best['name']}")
    print(f"   F1-Score: {best['f1']:.4f}")
    print(f"   Accuracy: {best['accuracy']:.4f}")
    return best


# ============================================
# 5. HYPERPARAMETER TUNING
# ============================================
def tune_best_model(best_result: dict, X_train, y_train) -> dict:
    """
    Perform hyperparameter tuning on the best model using GridSearchCV.

    GridSearchCV systematically tries all combinations of hyperparameters
    and selects the best one using cross-validation.

    Parameters
    ----------
    best_result : dict
        The result dict for the best model (from select_best_model).
    X_train, y_train : array-like
        Training data for cross-validation.

    Returns
    -------
    dict
        Updated result with the tuned model.
    """
    print("\n" + "=" * 60)
    print(f"🔧 HYPERPARAMETER TUNING: {best_result['name']}")
    print("=" * 60)

    model_name = best_result["name"]

    # Define parameter grids for each model type
    param_grids = {
        "Logistic Regression": {
            "C": [0.01, 0.1, 1, 10],
            "penalty": ["l2"],
            "solver": ["lbfgs"],
        },
        "Decision Tree": {
            "max_depth": [5, 10, 15, 20],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        },
        "Random Forest": {
            "n_estimators": [100, 200],
            "max_depth": [10, 15, 20],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
        },
        "XGBoost": {
            "n_estimators": [100, 200],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1, 0.2],
            "subsample": [0.8, 1.0],
        },
        "SVM": {
            "C": [1, 10],
            "kernel": ["rbf"],
            "gamma": ["scale"],
        },
    }

    param_grid = param_grids.get(model_name, {})

    if not param_grid:
        print("   ⚠️ No parameter grid defined for this model. Skipping tuning.")
        return best_result

    # Run GridSearchCV
    print(f"   🔍 Searching {len(param_grid)} hyperparameters...")
    grid_search = GridSearchCV(
        best_result["model"].__class__(**{
            k: v for k, v in best_result["model"].get_params().items()
            if k not in param_grid
        }),
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
        verbose=0,
    )

    start = time.time()
    grid_search.fit(X_train, y_train)
    tune_time = time.time() - start

    print(f"   ✅ Best parameters: {grid_search.best_params_}")
    print(f"   ✅ Best CV F1-Score: {grid_search.best_score_:.4f}")
    print(f"   ⏱️  Tuning time: {tune_time:.2f}s")

    best_result["model"] = grid_search.best_estimator_
    best_result["best_params"] = grid_search.best_params_
    best_result["cv_f1_score"] = grid_search.best_score_

    return best_result


# ============================================
# 6. CROSS-VALIDATION
# ============================================
def cross_validate_model(model, X, y, cv: int = 5) -> dict:
    """
    Perform k-fold cross-validation and report results.

    Cross-validation gives a more reliable estimate of model performance
    by training and testing on different subsets of the data.

    Parameters
    ----------
    model : sklearn estimator
        Trained model.
    X, y : array-like
        Full dataset (will be split internally).
    cv : int
        Number of folds (default: 5).

    Returns
    -------
    dict with mean and std of each metric.
    """
    print(f"\n📊 {cv}-Fold Cross-Validation...")

    scoring_metrics = ["accuracy", "precision", "recall", "f1"]
    results = {}

    for metric in scoring_metrics:
        scores = cross_val_score(model, X, y, cv=cv, scoring=metric, n_jobs=-1)
        results[metric] = {"mean": scores.mean(), "std": scores.std()}
        print(f"   {metric:<12s}: {scores.mean():.4f} ± {scores.std():.4f}")

    return results


# ============================================
# 7. SAVE/LOAD MODEL
# ============================================
def save_model(model, filename: str = "best_model.joblib") -> str:
    """Save a trained model to the models/ directory."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    filepath = os.path.join(MODELS_DIR, filename)
    joblib.dump(model, filepath)
    print(f"\n💾 Model saved to: {filepath}")
    return filepath


def load_model(filename: str = "best_model.joblib"):
    """Load a saved model from the models/ directory."""
    filepath = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model not found at: {filepath}")
    model = joblib.load(filepath)
    print(f"   ✅ Model loaded from: {filepath}")
    return model
