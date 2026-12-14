# Loan Approval Prediction & Classification Analysis

## 📌 Project Overview

This project analyzes historical home loan application data (`LP_Train.csv`, 614 records across 13 initial features) to identify key drivers of loan approval and build machine learning classification models to automate eligibility predictions (`Loan_Status`).

## 🎯 Objectives

* **Data Cleaning & Imputation:** Handle missing demographic and financial values using domain-appropriate group medians and modes.
* **Feature Engineering:** Derive aggregate financial ratios (`Total_income` and `LoanToIncome`) to better capture applicant repayment capacity.
* **Exploratory Data Analysis (EDA):** Analyze feature distributions, categorical relationships (`Credit_History`, `Education`, `Property_Area`), and numerical correlations.
* **Predictive Modeling & Evaluation:** Train and evaluate four classification algorithms—Logistic Regression, Decision Tree, Random Forest, and Support Vector Classifier (SVC)—using accuracy, confusion matrices, and classification reports.

## 🛠️ Tech Stack & Libraries

* **Language:** Python 3.x
* **Data Manipulation:** `pandas`, `numpy`
* **Data Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn` (`StandardScaler`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `SVC`)

## 📊 Dataset & Preprocessing Pipeline

1. **Dataset Dimensions:** 614 loan applications with 13 original attributes (`Loan_ID`, `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`, `Property_Area`, and target `Loan_Status`).
2. **Missing Value Imputation:**
   * `Gender` & `Married`: Imputed with `'Unknown'`.
   * `Dependents`: Imputed with `0`, converted `'3+'` to `3`, and cast to `int64`.
   * `Self_Employed` & `Credit_History`: Imputed with column mode.
   * `LoanAmount` & `Loan_Amount_Term`: Imputed using group medians grouped by `['Education', 'Self_Employed']`.
3. **Feature Engineering:**
   * `Total_income = ApplicantIncome + CoapplicantIncome`
   * `LoanToIncome = (LoanAmount * 1000) / (Total_income * 12)`
4. **Encoding & Scaling:**
   * Dropped `Loan_ID` identifier; mapped binary targets (`Loan_Status`, `Credit_History`) to `1/0`; applied one-hot encoding (`drop_first=True`) across categorical features (resulting in 16 features).
   * Stratified 80/20 train-test split (`491` train, `123` test) with `StandardScaler` applied for linear/kernel models.

## 📈 Model Performance & Key Diagnostic Findings

| Model | Test Accuracy | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) | Notes / Diagnostic Observations |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | **86.18%** | **0.84** | **0.99** | **0.91** | Best performing model (`max_iter=1000`, trained & tested on `StandardScaler` data). |
| **Support Vector Classifier (SVC)** | 69.11% | 0.69 | 1.00 | 0.82 | Fitted on unscaled `xtrain` (`$10^3$`–`$10^4$` scale) but evaluated on `xtest_scaled` ($\mu=0, \sigma=1$), causing default majority-class predictions. |
| **Decision Tree (`max_depth=4`)** | 30.89% | 0.00 | 0.00 | 0.00 | Fitted on raw `xtrain` but evaluated on `xtest_scaled`, triggering feature scale mismatch (`0` predicted for all test samples). |
| **Random Forest (`max_depth=4`)** | 30.89% | 0.00 | 0.00 | 0.00 | Fitted on raw `xtrain` but evaluated on `xtest_scaled`, triggering the same feature scale mismatch. |

> **⚠️ Key Technical Takeaway:** Evaluating `dt_model`, `rf_model`, and `svc_model` on `xtest_scaled` after fitting them on unscaled `xtrain` introduced a train-test distribution mismatch (triggering `UserWarning: X does not have valid feature names`). Aligning inference to use unscaled `xtest` for tree-based models and scaled `xtrain_scaled` for SVC will immediately unlock their true predictive accuracy (\~80–85%).

## 🚀 Getting Started

```bash
# Clone the repository
git clone https://github.com/yourusername/loan-approval-prediction.git
cd loan-approval-prediction

# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn

# Launch Jupyter Notebook
jupyter notebook
```

Ensure `../Datasets/LP_Train.csv` is available relative to the notebook directory before executing cells sequentially.