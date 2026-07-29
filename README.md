# Machine Learning Assignment: Housing Price & Customer Churn Analysis

This repository contains end-to-end Machine Learning pipelines for two tasks:

1. Housing Price Prediction (Regression)
2. Customer Churn Prediction (Binary Classification)

---

## 📂 Project Structure

```
.
├── housing.csv                      # Housing dataset
├── customers.csv                    # Customer churn dataset
├── explore_housing.py               # Housing EDA, preprocessing, model training & evaluation
├── explore_customers.py             # Customer EDA, preprocessing, model training & evaluation
├── housing_actual_vs_predicted.png  # Visualization output for Housing model
├── customers_confusion_matrix.png   # Visualization output for Customer model
├── requirements.txt                 # Project dependencies
└── README.md                        # Project documentation
```

---

## 🛠️ Overview of Tasks

### 1. Housing Price Prediction (`explore_housing.py`)

* **Task Type:** Supervised Regression
* **Model:** Linear Regression
* **Preprocessing:**
  * Imputed missing `bedrooms` with median.
  * Imputed missing `neighborhood` with mode.
  * One-hot encoded categorical variables (`neighborhood`).
* **Evaluation Metrics:** MAE, RMSE, R² Score.
* **Output:** Saves scatter plot `housing_actual_vs_predicted.png`.

### 2. Customer Churn Prediction (`explore_customers.py`)

* **Task Type:** Supervised Binary Classification
* **Model:** Logistic Regression
* **Preprocessing:**
  * Imputed missing `income` with median.
  * Imputed missing `contract_type` with mode.
  * One-hot encoded categorical variables (`contract_type`, `payment_method`).
* **Evaluation Metrics:** Accuracy, Confusion Matrix, Classification Report (Precision, Recall, F1-Score).
* **Output:** Saves heatmap plot `customers_confusion_matrix.png`.

---

## 🚀 Setup & Execution

### Prerequisites

Ensure you have Python 3.10+ installed.

### 1. Setup Virtual Environment

```bash
# Create virtual environment
python -m venv .venv

# Activate environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib
```

### 3. Run Scripts

Run the scripts independently in your terminal:

```bash
# Run Housing Regression Pipeline
python explore_housing.py

# Run Customer Churn Classification Pipeline
python explore_customers.py
```
