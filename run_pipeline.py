"""
============================================
run_pipeline.py — End-to-End Pipeline Runner
============================================
This script executes the COMPLETE machine learning pipeline:
  1. Generate/Load dataset
  2. Data inspection & understanding
  3. Preprocessing & cleaning
  4. Feature engineering
  5. Exploratory Data Analysis (EDA)
  6. Model training (5 models)
  7. Model evaluation & visualization
  8. Hyperparameter tuning
  9. Cross-validation
  10. Save best model

Usage:
    python run_pipeline.py

This is the single command to run the entire project pipeline.
============================================
"""

import os
import sys
import time

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.utils import (
    generate_telco_dataset, save_dataset, inspect_dataset,
    print_column_descriptions, run_full_eda
)
from src.preprocessing import run_preprocessing_pipeline, load_data, clean_data
from src.feature_engineering import engineer_features
from src.train import train_all_models, select_best_model, tune_best_model, cross_validate_model, save_model
from src.evaluate import run_full_evaluation


def main():
    """Run the complete ML pipeline from data generation to model saving."""

    start_time = time.time()

    print("\n" + "🔷" * 30)
    print("  CUSTOMER CHURN PREDICTION SYSTEM")
    print("  End-to-End Machine Learning Pipeline")
    print("🔷" * 30)

    # =============================================
    # PHASE 1: DATASET GENERATION
    # =============================================
    print("\n\n" + "=" * 60)
    print("📌 PHASE 1: DATASET GENERATION")
    print("=" * 60)

    data_path = os.path.join(PROJECT_ROOT, "data", "telco_customer_churn.csv")

    if os.path.exists(data_path):
        print(f"   ✅ Dataset already exists at: {data_path}")
    else:
        print("   Generating synthetic Telco Customer Churn dataset...")
        df_raw = generate_telco_dataset()
        save_dataset(df_raw)

    # =============================================
    # PHASE 2: DATA UNDERSTANDING
    # =============================================
    print("\n\n" + "=" * 60)
    print("📌 PHASE 2: DATA UNDERSTANDING")
    print("=" * 60)

    df_raw = load_data(data_path)
    print_column_descriptions()
    inspect_dataset(df_raw)

    # =============================================
    # PHASE 3: PREPROCESSING
    # =============================================
    print("\n\n" + "=" * 60)
    print("📌 PHASE 3: DATA PREPROCESSING")
    print("=" * 60)

    pipeline_result = run_preprocessing_pipeline(data_path)
    X_train = pipeline_result["X_train"]
    X_test = pipeline_result["X_test"]
    y_train = pipeline_result["y_train"]
    y_test = pipeline_result["y_test"]
    scaler = pipeline_result["scaler"]
    feature_columns = pipeline_result["feature_columns"]
    clean_df = pipeline_result["clean_df"]

    # =============================================
    # PHASE 4: FEATURE ENGINEERING
    # =============================================
    print("\n\n" + "=" * 60)
    print("📌 PHASE 4: FEATURE ENGINEERING")
    print("=" * 60)

    # Apply feature engineering to train and test sets
    # We need to add the engineered features to our training data
    X_train_fe = engineer_features(X_train.copy())
    X_test_fe = engineer_features(X_test.copy())

    # Update feature columns
    feature_columns_fe = list(X_train_fe.columns)

    # Update the preprocessor with new feature columns
    from src.preprocessing import save_preprocessor
    save_preprocessor(scaler, feature_columns_fe)

    print(f"\n   📊 Training features: {X_train_fe.shape[1]}")
    print(f"   📊 Training samples:  {X_train_fe.shape[0]}")

    # =============================================
    # PHASE 5: EDA (on clean, unencoded data)
    # =============================================
    print("\n\n" + "=" * 60)
    print("📌 PHASE 5: EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Run EDA on the clean (unencoded) data for meaningful plots
    run_full_eda(clean_df)

    # =============================================
    # PHASE 6: MODEL TRAINING
    # =============================================
    print("\n\n" + "=" * 60)
    print("📌 PHASE 6: MODEL TRAINING")
    print("=" * 60)

    results = train_all_models(X_train_fe, y_train, X_test_fe, y_test)

    # =============================================
    # PHASE 7: MODEL SELECTION & TUNING
    # =============================================
    print("\n\n" + "=" * 60)
    print("📌 PHASE 7: MODEL SELECTION & HYPERPARAMETER TUNING")
    print("=" * 60)

    best_result = select_best_model(results)
    best_result = tune_best_model(best_result, X_train_fe, y_train)

    # Re-evaluate after tuning
    from sklearn.metrics import accuracy_score, f1_score
    y_pred_tuned = best_result["model"].predict(X_test_fe)
    best_result["accuracy"] = accuracy_score(y_test, y_pred_tuned)
    best_result["f1"] = f1_score(y_test, y_pred_tuned)
    print(f"\n   📊 After tuning — Accuracy: {best_result['accuracy']:.4f}, F1: {best_result['f1']:.4f}")

    # =============================================
    # PHASE 8: CROSS-VALIDATION
    # =============================================
    print("\n\n" + "=" * 60)
    print("📌 PHASE 8: CROSS-VALIDATION")
    print("=" * 60)

    import pandas as pd
    X_full = pd.concat([X_train_fe, X_test_fe])
    y_full = pd.concat([y_train, y_test])
    cross_validate_model(best_result["model"], X_full, y_full)

    # =============================================
    # PHASE 9: EVALUATION & VISUALIZATION
    # =============================================
    print("\n\n" + "=" * 60)
    print("📌 PHASE 9: MODEL EVALUATION & VISUALIZATION")
    print("=" * 60)

    # Re-train all models on feature-engineered data for fair comparison
    run_full_evaluation(results, best_result, X_test_fe, y_test, feature_columns_fe)

    # =============================================
    # PHASE 10: SAVE BEST MODEL
    # =============================================
    print("\n\n" + "=" * 60)
    print("📌 PHASE 10: SAVING BEST MODEL")
    print("=" * 60)

    save_model(best_result["model"])

    # Print final classification report
    print(f"\n📋 Final Classification Report ({best_result['name']}):")
    print("-" * 50)
    print(best_result.get("classification_report", ""))

    # =============================================
    # SUMMARY
    # =============================================
    elapsed = time.time() - start_time
    print("\n" + "🔷" * 30)
    print("  ✅ PIPELINE COMPLETE!")
    print("🔷" * 30)
    print(f"\n   🏆 Best Model: {best_result['name']}")
    print(f"   📊 Accuracy:   {best_result['accuracy']:.4f}")
    print(f"   📊 F1-Score:   {best_result['f1']:.4f}")
    print(f"   ⏱️  Total Time: {elapsed:.1f}s")
    print(f"\n   📁 Model saved to:    models/best_model.joblib")
    print(f"   📁 Preprocessor:      models/preprocessor.joblib")
    print(f"   📁 EDA plots:         outputs/")
    print(f"\n   🚀 Next step: Run 'python app.py' to start the web app!")
    print()


if __name__ == "__main__":
    main()
