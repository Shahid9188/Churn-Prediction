# 🔮 Customer Churn Prediction System

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-017CEE?style=for-the-badge)
![Flask](https://img.shields.io/badge/Flask-3.0+-000000?style=for-the-badge&logo=flask&logoColor=white)

> A **production-quality, end-to-end Machine Learning project** that predicts whether a telecom customer is likely to churn based on their behavior and subscription details.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [ML Pipeline](#ml-pipeline)
- [Web Application](#web-application)
- [API Documentation](#api-documentation)
- [Model Performance](#model-performance)
- [Screenshots](#screenshots)
- [Future Improvements](#future-improvements)

---

## 🎯 Overview

Customer churn — when a customer stops using a company's product or service — is one of the most critical metrics for any subscription-based business. Acquiring new customers costs **5-25x more** than retaining existing ones.

This project builds a complete ML system that:
- Analyzes customer behavior patterns
- Identifies key churn indicators
- Predicts churn probability for individual customers
- Provides an interactive web interface for business users

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📊 **EDA Dashboard** | 8+ publication-quality visualizations |
| 🤖 **5 ML Models** | Logistic Regression, Decision Tree, Random Forest, XGBoost, SVM |
| ⚙️ **Feature Engineering** | 5 custom-engineered business features |
| 🔧 **Hyperparameter Tuning** | GridSearchCV optimization |
| 🌐 **Web Application** | Premium dark-themed Flask UI |
| 📦 **Batch Prediction** | CSV upload for bulk predictions |
| 🔌 **REST API** | JSON endpoint for integrations |
| 📈 **SHAP Explainability** | Feature impact analysis |
| 🐳 **Docker Support** | One-command deployment |

---

## 🛠 Tech Stack

- **Language:** Python 3.9+
- **ML:** Scikit-learn, XGBoost, imbalanced-learn
- **Data:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn, SHAP
- **Web:** Flask, Bootstrap 5
- **Model Persistence:** Joblib

---

## 📁 Project Structure

```
customer-churn-prediction/
├── data/                        # Dataset (auto-generated)
├── models/                      # Saved models & preprocessors
├── notebooks/                   # Jupyter notebooks (optional)
├── outputs/                     # EDA plots & evaluation charts
├── src/
│   ├── __init__.py
│   ├── preprocessing.py         # Data cleaning & encoding
│   ├── feature_engineering.py   # Custom feature creation
│   ├── train.py                 # Model training & tuning
│   ├── evaluate.py              # Evaluation & visualization
│   ├── predict.py               # Prediction pipeline
│   └── utils.py                 # Dataset generator & EDA plots
├── static/css/style.css         # Premium dark theme
├── static/js/main.js            # Frontend interactivity
├── templates/                   # HTML templates (4 pages)
├── app.py                       # Flask web server
├── run_pipeline.py              # End-to-end CLI pipeline
├── requirements.txt             # Dependencies
├── Dockerfile                   # Docker support
├── .gitignore
└── README.md
```

---

## 🚀 Installation

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Create a virtual environment
python -m venv venv

# 3. Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

---

## 📖 Usage

### Step 1: Run the ML Pipeline

```bash
python run_pipeline.py
```

This single command:
- Generates the dataset (7,043 customer records)
- Cleans and preprocesses the data
- Engineers 5 new features
- Generates 8 EDA visualizations
- Trains 5 ML models
- Selects and tunes the best model
- Saves the model and preprocessor

### Step 2: Launch the Web App

```bash
python app.py
```

Open your browser to `http://localhost:5000`

### Docker (Alternative)

```bash
docker build -t churn-predictor .
docker run -p 5000:5000 churn-predictor
```

---

## 🔬 ML Pipeline

### Data Preprocessing
- Fix TotalCharges data type (blank strings → NaN → median)
- Drop non-predictive customerID
- Label encode binary columns
- One-hot encode multi-class categoricals
- StandardScaler for numerical features
- SMOTE for class imbalance

### Engineered Features

| Feature | Formula | Business Meaning |
|---------|---------|-----------------|
| AvgMonthlySpend | TotalCharges / (tenure + 1) | Historical spending efficiency |
| IsLongTermCustomer | tenure > 24 | Loyalty indicator |
| ServiceCount | Sum of active services | Customer engagement depth |
| HasHighValueContract | Contract != Month-to-month | Commitment level |
| ChargesPerService | MonthlyCharges / (ServiceCount + 1) | Value per service |

### Models Trained

1. **Logistic Regression** — Linear baseline
2. **Decision Tree** — Non-linear, interpretable
3. **Random Forest** — Robust ensemble
4. **XGBoost** — Gradient boosting (typically best)
5. **SVM** — Margin-based classifier

---

## 🌐 Web Application

| Page | URL | Description |
|------|-----|-------------|
| **Predictor** | `/` | Customer input form |
| **Result** | `/predict` | Prediction with probability gauge |
| **Dashboard** | `/dashboard` | EDA & evaluation charts |
| **Batch** | `/batch` | CSV upload for bulk predictions |

---

## 🔌 API Documentation

### POST `/api/predict`

**Request:**
```json
{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 79.85,
    "TotalCharges": 958.2
}
```

**Response:**
```json
{
    "prediction": "Churn",
    "probability": 0.7834,
    "risk_level": "High",
    "confidence": 78.3
}
```

---

## 📊 Model Performance

Results will be printed during pipeline execution. Typical performance:

| Metric | Score |
|--------|-------|
| Accuracy | ~78-82% |
| Precision | ~72-78% |
| Recall | ~68-75% |
| F1-Score | ~70-76% |
| ROC-AUC | ~0.82-0.86 |

---

## 📸 Screenshots

> Run the pipeline and web app to generate screenshots. All EDA and evaluation charts are saved in the `outputs/` directory.

---

## 🔮 Future Improvements

- [ ] Real-time model monitoring & drift detection
- [ ] A/B testing for retention strategies
- [ ] Customer lifetime value prediction
- [ ] Deep learning model (Neural Network)
- [ ] Streamlit dashboard alternative
- [ ] CI/CD with GitHub Actions
- [ ] Cloud deployment (AWS/GCP/Render)
- [ ] Login system & user management

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

## 🙏 Acknowledgments

- Dataset inspired by [IBM Telco Customer Churn](https://www.kaggle.com/blastchar/telco-customer-churn)
- Built with Scikit-learn, XGBoost, and Flask
- UI powered by Bootstrap 5

---

**⭐ If you found this project helpful, give it a star on GitHub!**
