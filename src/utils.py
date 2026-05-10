"""
============================================
utils.py — Utility Functions
============================================
This module provides:
  1. Synthetic dataset generator (Telco Customer Churn)
  2. Plotting helper functions for EDA
  3. Common utility functions used across the project

Why synthetic data?
  - The real Telco dataset from Kaggle requires manual download.
  - Our synthetic version faithfully replicates column names,
    data types, distributions, and churn rates (~26%).
  - This ensures the project runs immediately with no setup friction.
============================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# CONFIGURATION
# ============================================
RANDOM_SEED = 42
DATASET_SIZE = 7043  # Matches real Telco dataset size
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

# Set consistent plot styling
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "font.family": "sans-serif",
})
sns.set_theme(style="whitegrid", palette="muted")


# ============================================
# 1. SYNTHETIC DATASET GENERATOR
# ============================================
def generate_telco_dataset(n_samples: int = DATASET_SIZE, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate a synthetic Telco Customer Churn dataset.

    This function creates a realistic dataset that mirrors the structure
    and statistical properties of the IBM Telco Customer Churn dataset.

    Parameters
    ----------
    n_samples : int
        Number of customer records to generate (default: 7043).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DataFrame with 21 columns matching the Telco dataset schema.
    """
    rng = np.random.RandomState(seed)

    # --- Customer ID ---
    customer_ids = [f"{i:04d}-{''.join(rng.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), 5))}" for i in range(1, n_samples + 1)]

    # --- Demographics ---
    gender = rng.choice(["Male", "Female"], n_samples)
    senior_citizen = rng.choice([0, 1], n_samples, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], n_samples, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], n_samples, p=[0.30, 0.70])

    # --- Tenure (months) — exponential-ish distribution ---
    tenure = np.clip(rng.exponential(scale=32, size=n_samples), 1, 72).astype(int)

    # --- Phone Service ---
    phone_service = rng.choice(["Yes", "No"], n_samples, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], n_samples, p=[0.42, 0.58])
    )

    # --- Internet Service ---
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], n_samples, p=[0.34, 0.44, 0.22]
    )

    # --- Internet-dependent services ---
    internet_dependent_services = {}
    for svc in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
        internet_dependent_services[svc] = np.where(
            internet_service == "No",
            "No internet service",
            rng.choice(["Yes", "No"], n_samples, p=[0.40, 0.60])
        )

    # --- Contract ---
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        n_samples, p=[0.55, 0.21, 0.24]
    )

    # --- Billing ---
    paperless_billing = rng.choice(["Yes", "No"], n_samples, p=[0.59, 0.41])

    # --- Payment Method ---
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n_samples, p=[0.34, 0.23, 0.22, 0.21]
    )

    # --- Monthly Charges (depends on services) ---
    base_charge = 20.0
    monthly_charges = base_charge + rng.uniform(0, 10, n_samples)
    monthly_charges += np.where(internet_service == "Fiber optic", rng.uniform(25, 40, n_samples), 0)
    monthly_charges += np.where(internet_service == "DSL", rng.uniform(10, 25, n_samples), 0)
    monthly_charges += np.where(phone_service == "Yes", rng.uniform(5, 15, n_samples), 0)
    for svc_vals in internet_dependent_services.values():
        monthly_charges += np.where(svc_vals == "Yes", rng.uniform(3, 12, n_samples), 0)
    monthly_charges = np.round(monthly_charges, 2)

    # --- Total Charges ---
    total_charges = np.round(monthly_charges * tenure + rng.normal(0, 50, n_samples), 2)
    total_charges = np.maximum(total_charges, monthly_charges)  # Can't be less than one month

    # Introduce a few blank TotalCharges (mimics the real dataset quirk)
    blank_indices = rng.choice(n_samples, size=11, replace=False)
    total_charges_str = total_charges.astype(str)
    total_charges_str[blank_indices] = " "

    # --- Churn (target variable) ---
    # Churn probability depends on contract, tenure, charges, and services
    churn_prob = np.full(n_samples, 0.15)
    churn_prob += np.where(contract == "Month-to-month", 0.20, 0.0)
    churn_prob += np.where(contract == "Two year", -0.10, 0.0)
    churn_prob += np.where(tenure < 12, 0.10, 0.0)
    churn_prob += np.where(tenure > 48, -0.08, 0.0)
    churn_prob += np.where(internet_service == "Fiber optic", 0.08, 0.0)
    churn_prob += np.where(internet_dependent_services["OnlineSecurity"] == "Yes", -0.05, 0.0)
    churn_prob += np.where(internet_dependent_services["TechSupport"] == "Yes", -0.05, 0.0)
    churn_prob += np.where(monthly_charges > 70, 0.05, 0.0)
    churn_prob += np.where(payment_method == "Electronic check", 0.05, 0.0)
    churn_prob += np.where(senior_citizen == 1, 0.04, 0.0)
    churn_prob = np.clip(churn_prob, 0.05, 0.85)
    churn = np.where(rng.random(n_samples) < churn_prob, "Yes", "No")

    # --- Assemble DataFrame ---
    df = pd.DataFrame({
        "customerID": customer_ids,
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": internet_dependent_services["OnlineSecurity"],
        "OnlineBackup": internet_dependent_services["OnlineBackup"],
        "DeviceProtection": internet_dependent_services["DeviceProtection"],
        "TechSupport": internet_dependent_services["TechSupport"],
        "StreamingTV": internet_dependent_services["StreamingTV"],
        "StreamingMovies": internet_dependent_services["StreamingMovies"],
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges_str,
        "Churn": churn,
    })

    return df


def save_dataset(df: pd.DataFrame, filename: str = "telco_customer_churn.csv") -> str:
    """Save generated dataset to the data/ directory."""
    os.makedirs(DATA_DIR, exist_ok=True)
    filepath = os.path.join(DATA_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"✅ Dataset saved to: {filepath}")
    print(f"   Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    return filepath


# ============================================
# 2. EDA PLOTTING FUNCTIONS
# ============================================
def _save_plot(fig, filename: str):
    """Save a matplotlib figure to the outputs directory."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filepath = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(filepath, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   📊 Saved: {filepath}")
    return filepath


def plot_churn_distribution(df: pd.DataFrame) -> str:
    """
    Plot the distribution of the Churn target variable.
    Shows both a count bar chart and a percentage pie chart.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Bar chart
    churn_counts = df["Churn"].value_counts()
    colors = ["#2ecc71", "#e74c3c"]
    axes[0].bar(churn_counts.index, churn_counts.values, color=colors, edgecolor="white", linewidth=1.5)
    axes[0].set_title("Churn Count", fontweight="bold")
    axes[0].set_xlabel("Churn")
    axes[0].set_ylabel("Number of Customers")
    for i, (idx, val) in enumerate(zip(churn_counts.index, churn_counts.values)):
        axes[0].text(i, val + 50, str(val), ha="center", fontweight="bold", fontsize=12)

    # Pie chart
    axes[1].pie(
        churn_counts.values, labels=churn_counts.index,
        autopct="%1.1f%%", colors=colors, startangle=90,
        explode=(0, 0.05), shadow=True, textprops={"fontsize": 12}
    )
    axes[1].set_title("Churn Percentage", fontweight="bold")

    fig.suptitle("Customer Churn Distribution", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_plot(fig, "01_churn_distribution.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    """
    Plot a correlation heatmap for all numerical features.
    Helps identify which features are strongly related to churn.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, square=True, linewidths=0.5, ax=ax,
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold")
    fig.tight_layout()
    return _save_plot(fig, "02_correlation_heatmap.png")


def plot_tenure_vs_churn(df: pd.DataFrame) -> str:
    """
    Plot tenure distribution grouped by churn status.
    Insight: Short-tenure customers churn more frequently.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    for label, color in zip(["No", "Yes"], ["#2ecc71", "#e74c3c"]):
        subset = df[df["Churn"] == label]
        ax.hist(subset["tenure"], bins=30, alpha=0.6, label=f"Churn={label}", color=color, edgecolor="white")
    ax.set_title("Tenure Distribution by Churn Status", fontsize=16, fontweight="bold")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Number of Customers")
    ax.legend()
    fig.tight_layout()
    return _save_plot(fig, "03_tenure_vs_churn.png")


def plot_monthly_charges_vs_churn(df: pd.DataFrame) -> str:
    """
    Box plot of monthly charges grouped by churn.
    Insight: Higher monthly charges correlate with higher churn.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    df.boxplot(column="MonthlyCharges", by="Churn", ax=ax,
               patch_artist=True,
               boxprops=dict(facecolor="#3498db", alpha=0.7),
               medianprops=dict(color="red", linewidth=2))
    ax.set_title("Monthly Charges by Churn Status", fontsize=16, fontweight="bold")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Monthly Charges ($)")
    fig.suptitle("")  # Remove default boxplot title
    fig.tight_layout()
    return _save_plot(fig, "04_monthly_charges_vs_churn.png")


def plot_contract_vs_churn(df: pd.DataFrame) -> str:
    """
    Stacked bar chart of contract type vs churn.
    Insight: Month-to-month contracts have the highest churn rate.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ct = pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
    ct.plot(kind="bar", stacked=True, color=["#2ecc71", "#e74c3c"], ax=ax, edgecolor="white", linewidth=0.5)
    ax.set_title("Contract Type vs Churn Rate (%)", fontsize=16, fontweight="bold")
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Percentage (%)")
    ax.legend(title="Churn", labels=["No", "Yes"])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    fig.tight_layout()
    return _save_plot(fig, "05_contract_vs_churn.png")


def plot_payment_method_vs_churn(df: pd.DataFrame) -> str:
    """
    Bar chart of payment method vs churn rate.
    Insight: Electronic check users churn significantly more.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    churn_rate = df.groupby("PaymentMethod")["Churn"].apply(lambda x: (x == "Yes").mean() * 100)
    churn_rate = churn_rate.sort_values(ascending=False)
    bars = ax.bar(range(len(churn_rate)), churn_rate.values, color=["#e74c3c", "#f39c12", "#3498db", "#2ecc71"], edgecolor="white")
    ax.set_xticks(range(len(churn_rate)))
    ax.set_xticklabels(churn_rate.index, rotation=15, ha="right")
    ax.set_title("Churn Rate by Payment Method", fontsize=16, fontweight="bold")
    ax.set_ylabel("Churn Rate (%)")
    # Add value labels on bars
    for bar, val in zip(bars, churn_rate.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f"{val:.1f}%", ha="center", fontweight="bold")
    fig.tight_layout()
    return _save_plot(fig, "06_payment_method_vs_churn.png")


def plot_internet_service_vs_churn(df: pd.DataFrame) -> str:
    """
    Grouped bar chart of internet service type vs churn.
    Insight: Fiber optic customers churn more than DSL users.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ct = pd.crosstab(df["InternetService"], df["Churn"])
    ct.plot(kind="bar", color=["#2ecc71", "#e74c3c"], ax=ax, edgecolor="white", linewidth=0.5)
    ax.set_title("Internet Service Type vs Churn", fontsize=16, fontweight="bold")
    ax.set_xlabel("Internet Service")
    ax.set_ylabel("Number of Customers")
    ax.legend(title="Churn")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    fig.tight_layout()
    return _save_plot(fig, "07_internet_service_vs_churn.png")


def plot_services_breakdown(df: pd.DataFrame) -> str:
    """
    Horizontal bar chart showing churn rate by each add-on service.
    Helps identify which services improve customer retention.
    """
    services = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                 "TechSupport", "StreamingTV", "StreamingMovies"]

    churn_rates = {}
    for svc in services:
        svc_df = df[df[svc].isin(["Yes", "No"])]
        for val in ["Yes", "No"]:
            subset = svc_df[svc_df[svc] == val]
            rate = (subset["Churn"] == "Yes").mean() * 100
            churn_rates[f"{svc} = {val}"] = rate

    fig, ax = plt.subplots(figsize=(10, 8))
    labels = list(churn_rates.keys())
    values = list(churn_rates.values())
    colors = ["#2ecc71" if "= Yes" in l else "#e74c3c" for l in labels]
    ax.barh(labels, values, color=colors, edgecolor="white")
    ax.set_xlabel("Churn Rate (%)")
    ax.set_title("Churn Rate by Service Subscription", fontsize=16, fontweight="bold")
    for i, v in enumerate(values):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)
    fig.tight_layout()
    return _save_plot(fig, "08_services_breakdown.png")


def run_full_eda(df: pd.DataFrame) -> list:
    """
    Run all EDA plots and return list of saved file paths.

    Parameters
    ----------
    df : pd.DataFrame
        The preprocessed (but not encoded) dataset with 'Churn' column.

    Returns
    -------
    list of str
        Paths to all saved plot images.
    """
    print("\n📊 Running Exploratory Data Analysis...")
    print("=" * 50)

    plots = [
        plot_churn_distribution(df),
        plot_correlation_heatmap(df),
        plot_tenure_vs_churn(df),
        plot_monthly_charges_vs_churn(df),
        plot_contract_vs_churn(df),
        plot_payment_method_vs_churn(df),
        plot_internet_service_vs_churn(df),
        plot_services_breakdown(df),
    ]

    print(f"\n✅ EDA complete! {len(plots)} plots saved to: {OUTPUT_DIR}")
    return plots


# ============================================
# 3. DATA INSPECTION HELPERS
# ============================================
def inspect_dataset(df: pd.DataFrame):
    """
    Print a comprehensive summary of the dataset.
    Useful for the Data Understanding phase.
    """
    print("\n" + "=" * 60)
    print("📋 DATASET OVERVIEW")
    print("=" * 60)

    print(f"\n🔹 Shape: {df.shape[0]} rows × {df.shape[1]} columns")

    print(f"\n🔹 Columns ({len(df.columns)}):")
    for i, col in enumerate(df.columns, 1):
        print(f"   {i:2d}. {col:<22s} — dtype: {df[col].dtype}")

    print(f"\n🔹 Missing Values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("   None found (but check for blank strings!)")
    else:
        for col, count in missing[missing > 0].items():
            print(f"   {col}: {count} missing ({count/len(df)*100:.2f}%)")

    print(f"\n🔹 Duplicates: {df.duplicated().sum()}")

    print(f"\n🔹 Statistical Summary (Numerical):")
    print(df.describe().round(2).to_string())

    print(f"\n🔹 Target Variable Distribution:")
    if "Churn" in df.columns:
        churn_counts = df["Churn"].value_counts()
        for label, count in churn_counts.items():
            pct = count / len(df) * 100
            print(f"   {label}: {count} ({pct:.1f}%)")


# ============================================
# 4. COLUMN DOCUMENTATION
# ============================================
COLUMN_DESCRIPTIONS = {
    "customerID":       "Unique identifier for each customer",
    "gender":           "Customer gender (Male/Female)",
    "SeniorCitizen":    "Whether the customer is a senior citizen (1=Yes, 0=No)",
    "Partner":          "Whether the customer has a partner (Yes/No)",
    "Dependents":       "Whether the customer has dependents (Yes/No)",
    "tenure":           "Number of months the customer has stayed with the company",
    "PhoneService":     "Whether the customer has phone service (Yes/No)",
    "MultipleLines":    "Whether the customer has multiple phone lines",
    "InternetService":  "Type of internet service (DSL/Fiber optic/No)",
    "OnlineSecurity":   "Whether the customer has online security add-on",
    "OnlineBackup":     "Whether the customer has online backup add-on",
    "DeviceProtection": "Whether the customer has device protection add-on",
    "TechSupport":      "Whether the customer has tech support add-on",
    "StreamingTV":      "Whether the customer has streaming TV add-on",
    "StreamingMovies":  "Whether the customer has streaming movies add-on",
    "Contract":         "Type of contract (Month-to-month/One year/Two year)",
    "PaperlessBilling": "Whether the customer uses paperless billing (Yes/No)",
    "PaymentMethod":    "How the customer pays (Electronic check/Mailed check/Bank transfer/Credit card)",
    "MonthlyCharges":   "Amount charged to the customer monthly ($)",
    "TotalCharges":     "Total amount charged to the customer ($)",
    "Churn":            "Whether the customer churned (Yes/No) — TARGET VARIABLE",
}


def print_column_descriptions():
    """Print a business-friendly explanation of every column."""
    print("\n" + "=" * 60)
    print("📖 COLUMN DESCRIPTIONS")
    print("=" * 60)
    for col, desc in COLUMN_DESCRIPTIONS.items():
        print(f"  • {col:<22s} — {desc}")
