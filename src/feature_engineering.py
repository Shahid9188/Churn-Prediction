"""
============================================
feature_engineering.py — Feature Engineering
============================================
This module creates new, meaningful features from existing data
to improve model performance and capture business insights.

Feature engineering is one of the most impactful steps in ML.
A well-crafted feature can improve model accuracy more than
switching to a fancier algorithm.

New Features Created:
  1. AvgMonthlySpend    — Spending efficiency metric
  2. IsLongTermCustomer — Loyalty indicator
  3. ServiceCount       — Customer engagement depth
  4. HasHighValueContract — Commitment level flag
  5. ChargesPerService  — Value per individual service
============================================
"""

import pandas as pd
import numpy as np


# ============================================
# INDIVIDUAL FEATURE FUNCTIONS
# ============================================

def add_avg_monthly_spend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average Monthly Spend = TotalCharges / (tenure + 1)

    Why this feature?
    -----------------
    MonthlyCharges shows current pricing, but AvgMonthlySpend reveals
    the customer's historical spending pattern. A customer who recently
    upgraded their plan will have a lower AvgMonthlySpend than their
    current MonthlyCharges, which could indicate a pricing shock that
    triggers churn.

    We add 1 to tenure to avoid division by zero for brand-new customers.
    """
    df = df.copy()
    df["AvgMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)
    return df


def add_is_long_term_customer(df: pd.DataFrame, threshold: int = 24) -> pd.DataFrame:
    """
    IsLongTermCustomer = 1 if tenure > threshold months, else 0

    Why this feature?
    -----------------
    Customers who have been with the company for over 2 years (24 months)
    exhibit fundamentally different behavior than newer customers. They
    have higher switching costs, established habits, and are less price-
    sensitive. This binary flag captures that loyalty effect cleanly.
    """
    df = df.copy()
    df["IsLongTermCustomer"] = (df["tenure"] > threshold).astype(int)
    return df


def add_service_count(df: pd.DataFrame) -> pd.DataFrame:
    """
    ServiceCount = number of services the customer subscribes to.

    Counts: PhoneService, MultipleLines, OnlineSecurity, OnlineBackup,
            DeviceProtection, TechSupport, StreamingTV, StreamingMovies

    Why this feature?
    -----------------
    Customers with more services have higher engagement with the company.
    They've built a deeper relationship and have more to lose by switching.
    Service count acts as a proxy for "stickiness" — the more services a
    customer uses, the less likely they are to churn.
    """
    df = df.copy()
    service_columns = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]

    # Handle both encoded (1/0) and raw ("Yes"/"No") formats
    count = pd.Series(0, index=df.index)
    for col in service_columns:
        if col in df.columns:
            if df[col].dtype == object:
                count += (df[col] == "Yes").astype(int)
            else:
                count += df[col]

    df["ServiceCount"] = count
    return df


def add_has_high_value_contract(df: pd.DataFrame) -> pd.DataFrame:
    """
    HasHighValueContract = 1 if Contract != 'Month-to-month', else 0

    Why this feature?
    -----------------
    Customers on annual or biannual contracts have made an explicit
    commitment to stay. They typically have lower churn rates because:
      - They've agreed to a longer term
      - They often received a discount for committing
      - Breaking the contract may have penalties

    This feature consolidates the contract type into a simple
    "committed vs not committed" signal.
    """
    df = df.copy()
    # Handle both raw and one-hot encoded formats
    if "Contract" in df.columns:
        df["HasHighValueContract"] = (df["Contract"] != "Month-to-month").astype(int)
    elif "Contract_One year" in df.columns:
        df["HasHighValueContract"] = (
            df.get("Contract_One year", 0) | df.get("Contract_Two year", 0)
        ).astype(int)
    return df


def add_charges_per_service(df: pd.DataFrame) -> pd.DataFrame:
    """
    ChargesPerService = MonthlyCharges / (ServiceCount + 1)

    Why this feature?
    -----------------
    This captures the value a customer gets per service. A high cost
    per service may indicate the customer isn't getting good value,
    which could drive churn. Conversely, a low cost per service means
    the customer is bundling effectively — a sign of engagement.

    We add 1 to ServiceCount to avoid division by zero.
    """
    df = df.copy()
    # Ensure ServiceCount exists
    if "ServiceCount" not in df.columns:
        df = add_service_count(df)
    df["ChargesPerService"] = df["MonthlyCharges"] / (df["ServiceCount"] + 1)
    return df


# ============================================
# FULL FEATURE ENGINEERING PIPELINE
# ============================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all feature engineering transformations.

    This function is designed to work on BOTH:
      - Raw data (before encoding) — for EDA purposes
      - Encoded data (after preprocessing) — for model training

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (raw or encoded).

    Returns
    -------
    pd.DataFrame
        DataFrame with 5 new engineered features added.
    """
    print("\n" + "=" * 60)
    print("⚙️  FEATURE ENGINEERING")
    print("=" * 60)

    original_cols = len(df.columns)

    df = add_avg_monthly_spend(df)
    print("   ✅ Added: AvgMonthlySpend (spending efficiency)")

    df = add_is_long_term_customer(df)
    print("   ✅ Added: IsLongTermCustomer (loyalty flag, threshold=24 months)")

    df = add_service_count(df)
    print("   ✅ Added: ServiceCount (engagement depth)")

    df = add_has_high_value_contract(df)
    print("   ✅ Added: HasHighValueContract (commitment level)")

    df = add_charges_per_service(df)
    print("   ✅ Added: ChargesPerService (value per service)")

    new_cols = len(df.columns) - original_cols
    print(f"\n   📊 Added {new_cols} new features. Total columns: {len(df.columns)}")

    return df
