"""
============================================
evaluate.py — Model Evaluation & Visualization
============================================
This module generates comprehensive evaluation visuals:
  1. ROC Curves (all models overlaid)
  2. AUC Score comparison
  3. Feature Importance plots
  4. Confusion Matrix heatmaps
  5. Model comparison bar charts
  6. SHAP explainability (for the best model)

Understanding Evaluation Metrics:
  - Accuracy:  How often is the model correct overall?
  - Precision: When the model says "churn", how often is it right?
  - Recall:    Of all actual churners, how many did the model catch?
  - F1-Score:  Harmonic mean of precision and recall (balances both)
  - ROC-AUC:   How well does the model distinguish churn vs no-churn?
               (1.0 = perfect, 0.5 = random guessing)
============================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix

# ============================================
# CONSTANTS
# ============================================
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _save_plot(fig, filename: str) -> str:
    """Save a matplotlib figure to the outputs directory."""
    filepath = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(filepath, bbox_inches="tight", facecolor="white", dpi=150)
    plt.close(fig)
    print(f"   📊 Saved: {filepath}")
    return filepath


# ============================================
# 1. ROC CURVE (ALL MODELS)
# ============================================
def plot_roc_curves(results: list, X_test, y_test) -> str:
    """
    Plot ROC curves for all models on the same chart.

    The ROC (Receiver Operating Characteristic) curve shows the trade-off
    between True Positive Rate (catching churners) and False Positive Rate
    (incorrectly flagging loyal customers). The closer the curve hugs the
    top-left corner, the better the model.

    AUC (Area Under Curve) = single number summarizing ROC performance.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6"]

    for i, result in enumerate(results):
        model = result["model"]
        name = result["name"]

        # Get probability scores (needed for ROC)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X_test)
        else:
            continue

        # Calculate ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)

        ax.plot(fpr, tpr, color=colors[i % len(colors)], linewidth=2,
                label=f"{name} (AUC = {roc_auc:.3f})")

    # Diagonal reference line (random classifier)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random (AUC = 0.500)")

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — All Models", fontsize=16, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    return _save_plot(fig, "09_roc_curves.png")


# ============================================
# 2. AUC COMPARISON BAR CHART
# ============================================
def plot_auc_comparison(results: list, X_test, y_test) -> str:
    """
    Bar chart comparing AUC scores across all models.
    Higher AUC = better at distinguishing churners from non-churners.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    names = []
    aucs = []
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6"]

    for result in results:
        model = result["model"]
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X_test)
        else:
            continue
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        names.append(result["name"])
        aucs.append(auc(fpr, tpr))

    bars = ax.bar(range(len(names)), aucs, color=colors[:len(names)], edgecolor="white", linewidth=1.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("AUC Score")
    ax.set_title("Model AUC Comparison", fontsize=16, fontweight="bold")
    ax.set_ylim(0.5, 1.0)

    for bar, val in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", fontweight="bold")

    fig.tight_layout()
    return _save_plot(fig, "10_auc_comparison.png")


# ============================================
# 3. CONFUSION MATRIX HEATMAP (BEST MODEL)
# ============================================
def plot_confusion_matrix(y_test, y_pred, model_name: str = "Best Model") -> str:
    """
    Plot a confusion matrix as a heatmap.

    Reading the matrix:
      - Top-left:     True Negatives  (correctly predicted "No Churn")
      - Top-right:    False Positives (wrongly predicted "Churn")
      - Bottom-left:  False Negatives (missed actual churners — BAD!)
      - Bottom-right: True Positives  (correctly caught churners — GOOD!)
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        linewidths=1, linecolor="white",
        annot_kws={"size": 16, "fontweight": "bold"}
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=16, fontweight="bold")
    fig.tight_layout()

    return _save_plot(fig, "11_confusion_matrix.png")


# ============================================
# 4. FEATURE IMPORTANCE
# ============================================
def plot_feature_importance(model, feature_names: list, model_name: str = "Model", top_n: int = 15) -> str:
    """
    Plot the top N most important features.

    Feature importance tells us which variables the model relies on
    most when making predictions. This is critical for:
      - Understanding WHY customers churn
      - Providing actionable business insights
      - Validating that the model learned sensible patterns
    """
    # Get feature importances (works for tree-based models)
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        print("   ⚠️ Model does not support feature importance.")
        return ""

    # Sort and select top N
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(top_features)))
    ax.barh(range(len(top_features)), top_importances[::-1], color=colors[::-1], edgecolor="white")
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features[::-1])
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Feature Importance — {model_name}", fontsize=16, fontweight="bold")

    fig.tight_layout()
    return _save_plot(fig, "12_feature_importance.png")


# ============================================
# 5. MODEL METRICS COMPARISON
# ============================================
def plot_metrics_comparison(results: list) -> str:
    """
    Grouped bar chart comparing accuracy, precision, recall, F1
    across all models. Provides a visual summary for quick comparison.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    metrics = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(results))
    width = 0.18
    colors = ["#3498db", "#2ecc71", "#f39c12", "#e74c3c"]

    for i, metric in enumerate(metrics):
        values = [r[metric] for r in results]
        bars = ax.bar(x + i * width, values, width, label=metric.capitalize(), color=colors[i], edgecolor="white")

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([r["name"] for r in results], rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison", fontsize=16, fontweight="bold")
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    return _save_plot(fig, "13_metrics_comparison.png")


# ============================================
# 6. SHAP EXPLAINABILITY (OPTIONAL)
# ============================================
def plot_shap_summary(model, X_test, feature_names: list) -> str:
    """
    Generate a SHAP summary plot for model explainability.

    SHAP (SHapley Additive exPlanations) values show:
      - Which features push the prediction toward churn (red)
      - Which features push away from churn (blue)
      - How much each feature contributes to each individual prediction

    This is invaluable for stakeholder communication and regulatory compliance.
    """
    try:
        import shap

        print("   🔍 Computing SHAP values (this may take a moment)...")

        # Use appropriate explainer based on model type
        model_type = type(model).__name__

        if model_type in ("RandomForestClassifier", "DecisionTreeClassifier", "XGBClassifier"):
            explainer = shap.TreeExplainer(model)
            # Use a sample for speed
            X_sample = X_test[:200] if len(X_test) > 200 else X_test
            shap_values = explainer.shap_values(X_sample)
        else:
            # KernelExplainer is extremely slow for SVM/Logistic Regression.
            # Skip SHAP for these models to keep pipeline fast.
            print(f"   ⚠️ SHAP skipped for {model_type} (KernelExplainer is too slow).")
            print("      Tip: SHAP works best with tree-based models (Random Forest, XGBoost).")
            return ""

        # Handle different SHAP output formats
        if isinstance(shap_values, list):
            shap_vals = shap_values[1]  # Class 1 (Churn) SHAP values
        else:
            shap_vals = shap_values

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_vals, X_sample, feature_names=feature_names, show=False)
        plt.title("SHAP Feature Impact on Churn Prediction", fontsize=14, fontweight="bold")
        plt.tight_layout()

        filepath = os.path.join(OUTPUT_DIR, "14_shap_summary.png")
        plt.savefig(filepath, bbox_inches="tight", facecolor="white", dpi=150)
        plt.close()
        print(f"   📊 Saved: {filepath}")
        return filepath

    except ImportError:
        print("   ⚠️ SHAP not installed. Install with: pip install shap")
        return ""
    except Exception as e:
        print(f"   ⚠️ SHAP analysis failed: {e}")
        return ""


# ============================================
# 7. RUN FULL EVALUATION
# ============================================
def run_full_evaluation(results: list, best_result: dict, X_test, y_test, feature_names: list) -> list:
    """
    Run all evaluation visualizations.

    Parameters
    ----------
    results : list of dict
        All model results from train_all_models().
    best_result : dict
        The best model result from select_best_model().
    X_test, y_test : array-like
        Test data.
    feature_names : list
        List of feature column names.

    Returns
    -------
    list of str
        Paths to saved evaluation plots.
    """
    print("\n" + "=" * 60)
    print("📈 MODEL EVALUATION")
    print("=" * 60)

    plots = []

    # ROC Curves
    print("\n📌 Plotting ROC Curves...")
    plots.append(plot_roc_curves(results, X_test, y_test))

    # AUC Comparison
    print("\n📌 Plotting AUC Comparison...")
    plots.append(plot_auc_comparison(results, X_test, y_test))

    # Confusion Matrix (best model)
    print("\n📌 Plotting Confusion Matrix...")
    y_pred = best_result["model"].predict(X_test)
    plots.append(plot_confusion_matrix(y_test, y_pred, best_result["name"]))

    # Feature Importance
    print("\n📌 Plotting Feature Importance...")
    fi_path = plot_feature_importance(best_result["model"], feature_names, best_result["name"])
    if fi_path:
        plots.append(fi_path)

    # Metrics Comparison
    print("\n📌 Plotting Metrics Comparison...")
    plots.append(plot_metrics_comparison(results))

    # SHAP (optional)
    print("\n📌 SHAP Explainability Analysis...")
    shap_path = plot_shap_summary(best_result["model"], X_test, feature_names)
    if shap_path:
        plots.append(shap_path)

    print(f"\n✅ Evaluation complete! {len(plots)} plots saved.")
    return plots
