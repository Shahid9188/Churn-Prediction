"""
============================================
preprocessing.py — Data Cleaning & Preprocessing
============================================
This module handles all data cleaning and transformation steps:
  1. Load raw CSV data
  2. Fix data type issues (TotalCharges blank strings)
  3. Handle missing values
  4. Drop non-predictive columns (customerID)
  5. Encode categorical variables
  6. Scale numerical features
  7. Handle class imbalance with SMOTE
  8. Split data into train/test sets

Design Decisions:
  - We use LabelEncoder for binary columns and OneHotEncoder
    for multi-class columns to preserve information.
  - StandardScaler is used for numerical features because many
    ML models (Logistic Regression, SVM) assume standardized inputs.
  - SMOTE is applied ONLY to training data to prevent data leakage.
============================================
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE

# ============================================
# CONSTANTS
# ============================================
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

# Columns that have binary Yes/No values
BINARY_COLUMNS = [
    "gender", "Partner", "Dependents", "PhoneService",
    "PaperlessBilling", "Churn"
]

# Columns that depend on another service (have "No internet/phone service" values)
DEPENDENT_COLUMNS = [
    "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
]

# Multi-class categorical columns for one-hot encoding
MULTICLASS_COLUMNS = ["InternetService", "Contract", "PaymentMethod"]

# Numerical columns to scale
NUMERICAL_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Target column
TARGET = "Churn"


# ============================================
# 1. LOAD DATA
# ============================================
def load_data(filepath: str = None) -> pd.DataFrame:
    """
    Load the Telco Customer Churn dataset from CSV.

    Parameters
    ----------
    filepath : str, optional
        Path to the CSV file. If None, looks in the default data/ directory.

    Returns
    -------
    pd.DataFrame
        Raw, unprocessed DataFrame.
    """
    if filepath is None:
        filepath = os.path.join(DATA_DIR, "telco_customer_churn.csv")

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at: {filepath}\n"
            "Run the pipeline first to generate the dataset."
        )

    df = pd.read_csv(filepath)
    print(f"✅ Data loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


# ============================================
# 2. CLEAN DATA
# ============================================
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataset by fixing data type issues and handling missing values.

    Steps:
      1. Convert TotalCharges from string to float (blank strings → NaN)
      2. Fill NaN TotalCharges with median
      3. Drop the customerID column (not useful for prediction)
      4. Remove duplicate rows

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset.
    """
    df = df.copy()

    # --- Fix TotalCharges ---
    # The real Telco dataset has TotalCharges as object dtype because
    # some values are blank strings " " (new customers with 0 tenure).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_missing = df["TotalCharges"].isna().sum()
    if n_missing > 0:
        median_val = df["TotalCharges"].median()
        df["TotalCharges"] = df["TotalCharges"].fillna(median_val)
        print(f"   🔧 Fixed {n_missing} missing TotalCharges values (filled with median: ${median_val:.2f})")

    # --- Drop customerID ---
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
        print("   🔧 Dropped 'customerID' column (non-predictive)")

    # --- Remove duplicates ---
    n_dupes = df.duplicated().sum()
    if n_dupes > 0:
        df = df.drop_duplicates()
        print(f"   🔧 Removed {n_dupes} duplicate rows")
    else:
        print("   ✅ No duplicate rows found")

    print(f"   ✅ Cleaned data shape: {df.shape}")
    return df


# ============================================
# 3. ENCODE FEATURES
# ============================================
def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode all categorical variables into numerical format.

    Strategy:
      - Binary columns (Yes/No, Male/Female): LabelEncoder (0/1)
      - Dependent service columns: Map "No internet/phone service" → "No",
        then LabelEncoder
      - Multi-class columns: One-hot encoding via pd.get_dummies

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset with categorical columns.

    Returns
    -------
    pd.DataFrame
        Fully numerical DataFrame ready for ML.
    """
    df = df.copy()

    # --- Encode binary columns ---
    le = LabelEncoder()
    for col in BINARY_COLUMNS:
        if col in df.columns:
            df[col] = le.fit_transform(df[col])

    # --- Handle dependent service columns ---
    # "No internet service" and "No phone service" both mean "No"
    for col in DEPENDENT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].replace({
                "No internet service": "No",
                "No phone service": "No"
            })
            df[col] = le.fit_transform(df[col])

    # --- One-hot encode multi-class columns ---
    df = pd.get_dummies(df, columns=MULTICLASS_COLUMNS, drop_first=True, dtype=int)

    print(f"   ✅ Encoding complete. Shape: {df.shape}")
    return df


# ============================================
# 4. SCALE FEATURES
# ============================================
def scale_features(df: pd.DataFrame, fit: bool = True, scaler: StandardScaler = None):
    """
    Scale numerical features using StandardScaler.

    StandardScaler transforms features to have mean=0 and std=1.
    This is important for algorithms like Logistic Regression and SVM
    that are sensitive to feature magnitudes.

    Parameters
    ----------
    df : pd.DataFrame
        Encoded dataset.
    fit : bool
        If True, fit a new scaler. If False, use the provided scaler.
    scaler : StandardScaler, optional
        Pre-fitted scaler for inference.

    Returns
    -------
    tuple (pd.DataFrame, StandardScaler)
        Scaled DataFrame and the fitted scaler.
    """
    df = df.copy()
    cols_to_scale = [c for c in NUMERICAL_COLUMNS if c in df.columns]

    if fit:
        scaler = StandardScaler()
        df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
        print(f"   ✅ Scaled {len(cols_to_scale)} numerical features")
    else:
        if scaler is None:
            raise ValueError("Must provide a fitted scaler when fit=False")
        df[cols_to_scale] = scaler.transform(df[cols_to_scale])

    return df, scaler


# ============================================
# 5. SPLIT DATA
# ============================================
def split_data(df: pd.DataFrame, target: str = TARGET, test_size: float = 0.2, random_state: int = 42):
    """
    Split data into training and test sets.

    Parameters
    ----------
    df : pd.DataFrame
        Fully preprocessed numerical DataFrame.
    target : str
        Name of the target column.
    test_size : float
        Proportion of data for testing (default: 20%).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    tuple (X_train, X_test, y_train, y_test)
    """
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"   ✅ Train set: {X_train.shape[0]} samples")
    print(f"   ✅ Test set:  {X_test.shape[0]} samples")
    print(f"   ✅ Churn rate — Train: {y_train.mean():.1%}, Test: {y_test.mean():.1%}")

    return X_train, X_test, y_train, y_test


# ============================================
# 6. HANDLE CLASS IMBALANCE (SMOTE)
# ============================================
def apply_smote(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42):
    """
    Apply SMOTE (Synthetic Minority Over-sampling Technique) to balance classes.

    SMOTE generates synthetic samples for the minority class (Churn=Yes)
    by interpolating between existing minority samples. This helps models
    learn to identify churners without being biased toward the majority class.

    IMPORTANT: SMOTE is applied ONLY to training data to prevent data leakage.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.

    Returns
    -------
    tuple (X_resampled, y_resampled)
    """
    print(f"\n   📊 Before SMOTE — Class distribution:")
    print(f"      No Churn:  {(y_train == 0).sum()}")
    print(f"      Churn:     {(y_train == 1).sum()}")

    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print(f"   📊 After SMOTE — Class distribution:")
    print(f"      No Churn:  {(y_resampled == 0).sum()}")
    print(f"      Churn:     {(y_resampled == 1).sum()}")
    print(f"   ✅ SMOTE applied successfully")

    return X_resampled, y_resampled


# ============================================
# 7. SAVE/LOAD PREPROCESSOR ARTIFACTS
# ============================================
def save_preprocessor(scaler: StandardScaler, feature_columns: list, filename: str = "preprocessor.joblib"):
    """
    Save the scaler and feature column names for use during inference.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    filepath = os.path.join(MODELS_DIR, filename)
    artifact = {
        "scaler": scaler,
        "feature_columns": feature_columns,
    }
    joblib.dump(artifact, filepath)
    print(f"   ✅ Preprocessor saved to: {filepath}")
    return filepath


def load_preprocessor(filename: str = "preprocessor.joblib") -> dict:
    """Load saved preprocessor artifacts."""
    filepath = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Preprocessor not found at: {filepath}")
    artifact = joblib.load(filepath)
    print(f"   ✅ Preprocessor loaded from: {filepath}")
    return artifact


# ============================================
# 8. FULL PREPROCESSING PIPELINE
# ============================================
def run_preprocessing_pipeline(filepath: str = None):
    """
    Execute the complete preprocessing pipeline end-to-end.

    Steps:
      1. Load data
      2. Clean data
      3. Encode features
      4. Scale numerical features
      5. Split into train/test
      6. Apply SMOTE to training data
      7. Save preprocessor artifacts

    Returns
    -------
    dict with keys:
        X_train, X_test, y_train, y_test, scaler, feature_columns, clean_df
    """
    print("\n" + "=" * 60)
    print("🔄 PREPROCESSING PIPELINE")
    print("=" * 60)

    # Step 1: Load
    print("\n📌 Step 1: Loading data...")
    df = load_data(filepath)

    # Keep a clean copy for EDA (before encoding)
    clean_df = clean_data(df.copy())

    # Step 2: Clean
    print("\n📌 Step 2: Cleaning data...")
    df = clean_data(df)

    # Step 3: Encode
    print("\n📌 Step 3: Encoding categorical features...")
    df = encode_features(df)

    # Step 4: Scale
    print("\n📌 Step 4: Scaling numerical features...")
    df, scaler = scale_features(df)

    # Step 5: Split
    print("\n📌 Step 5: Splitting into train/test sets...")
    X_train, X_test, y_train, y_test = split_data(df)

    # Step 6: SMOTE
    print("\n📌 Step 6: Applying SMOTE for class balance...")
    X_train_balanced, y_train_balanced = apply_smote(X_train, y_train)

    # Step 7: Save preprocessor
    print("\n📌 Step 7: Saving preprocessor artifacts...")
    feature_columns = list(X_train.columns)
    save_preprocessor(scaler, feature_columns)

    print("\n" + "=" * 60)
    print("✅ PREPROCESSING COMPLETE")
    print("=" * 60)

    return {
        "X_train": X_train_balanced,
        "X_test": X_test,
        "y_train": y_train_balanced,
        "y_test": y_test,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "clean_df": clean_df,
    }
