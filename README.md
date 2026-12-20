# Credit Risk Classification Using Gradient Boosting

End-to-end machine learning project (AI Minor Project 5) predicting consumer loan default risk on the Kaggle Credit Risk Dataset using a tuned `GradientBoostingClassifier` in scikit-learn.

## Project Overview
This project builds a reproducible, leakage-free supervised classification pipeline that inspects 32,581 credit bureau and loan application records, performs structured exploratory data analysis and data cleaning, benchmarks multiple boosting algorithms against a linear baseline, tunes hyperparameters with stratified cross-validation, and translates feature importances into actionable lending insights.

## Problem Statement
Given a borrower's demographic profile, annual income, housing tenure, employment length, loan purpose, assigned credit grade, loan amount, interest rate, loan-to-income ratio, and historical credit bureau default record, predict the binary target `loan_status` (`0` = Non-Default / Repaid, `1` = Default).

## Objectives
1. Inspect and diagnose real-world credit data quality issues (missing values, duplicates, impossible outliers, class imbalance).
2. Uncover key risk drivers through visual Exploratory Data Analysis (EDA).
3. Construct a leakage-free scikit-learn preprocessing pipeline using stratified 80:20 splitting.
4. Train, tune, and benchmark Gradient Boosting against Logistic Regression, AdaBoost, and HistGradientBoosting.
5. Evaluate performance using Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC, and PR-AUC.
6. Deliver an academic technical report, modular Python codebase, executed Jupyter notebook, and Vercel-ready web showcase.

## Dataset Description
- **Dataset Name:** Credit Risk Dataset
- **Kaggle Link:** https://www.kaggle.com/datasets/laotse/credit-risk-dataset
- **License:** CC BY-SA 4.0
- **Size:** 1.8 MB | **32,581 rows × 12 columns** (7 numerical features, 4 categorical features, 1 binary target)
- **Target Variable:** `loan_status` — 25,473 Non-Defaults (78.18%) and 7,108 Defaults (21.82%) in raw data.

## Technologies Used
- **Language:** Python 3.10+
- **Data & EDA:** Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning:** scikit-learn (`GradientBoostingClassifier`, `HistGradientBoostingClassifier`, `AdaBoostClassifier`, `LogisticRegression`, `ColumnTransformer`, `Pipeline`, `RandomizedSearchCV`)
- **Serialization & Notebooks:** Joblib, Jupyter Notebook (`nbformat`)
- **Web Showcase (Optional Vercel):** HTML5, CSS3, Vanilla JavaScript, Python Serverless Function (`vercel.json`)

## Project Workflow
```
Raw Kaggle CSV (32,581 x 12)
  -> Phase I: Problem Definition
  -> Phase II: Data Understanding & Visual EDA (4+ interpreted charts)
  -> Phase III: Structural Cleaning (drop 165 duplicates + 7 impossible outliers -> 32,409 rows)
  -> Stratified 80:20 Split (25,927 train / 6,482 test)
  -> Leak-Free Pipeline (Median Imputation + OneHotEncoding fit on train only)
  -> Phase IV: Boosting Model Development & 3-Fold RandomizedSearchCV Tuning
  -> Phase V: Test Evaluation, Overfitting Check & Feature Importance Interpretation
```

## Data Preprocessing
- **Duplicates:** Removed 165 exact duplicate rows to prevent train-test contamination.
- **Outliers:** Removed 5 rows with `person_age > 100` (max 144) and 2 rows with `person_emp_length > 60` (max 123).
- **Missing Values:** Imputed `person_emp_length` (887 missing after cleaning) and `loan_int_rate` (3,094 missing) with training-fold medians (`4.0` years and `10.99%`) inside `ColumnTransformer`.
- **Categorical Encoding:** Applied `OneHotEncoder(handle_unknown="ignore")` to `person_home_ownership`, `loan_intent`, `loan_grade`, and `cb_person_default_on_file`.

## Boosting Algorithm Explanation
**Gradient Boosting** builds an additive ensemble of shallow decision trees sequentially. Starting from the log-odds of the training default rate, each new tree `h_m(x)` is fit to the negative gradient of the binary cross-entropy loss (pseudo-residuals `y_i - p_{i,m-1}`) and added to the ensemble scaled by `learning_rate`. This allows the model to capture non-linear risk cliffs (such as loan-to-income > 30% combined with Grade D–G or renting) that linear models miss.

## Evaluation Metrics
- **Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC, and Confusion Matrix** evaluated strictly on the held-out 6,482-row test set.

## Results
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 86.41% | 75.74% | 55.71% | 0.6420 | 0.8703 | 0.7183 |
| AdaBoost Classifier | 88.55% | 81.07% | 62.20% | 0.7039 | 0.8924 | 0.7724 |
| Gradient Boosting (Default) | 92.98% | 95.04% | 71.65% | 0.8170 | 0.9308 | 0.8807 |
| HistGradientBoosting | 93.98% | 97.95% | 74.05% | 0.8434 | 0.9507 | 0.9082 |
| **Gradient Boosting (Tuned)** | **94.08%** | **96.66%** | **75.53%** | **0.8480** | **0.9546** | **0.9161** |

- **Confusion Matrix (Tuned GB):** 5,027 TN | 37 FP | 347 FN | 1,071 TP.
- **Generalization:** Train Accuracy 95.67% vs. Test Accuracy 94.08% (1.59 pp gap); 3-Fold CV ROC-AUC 0.9486 vs. Test ROC-AUC 0.9546.

## Key Findings
1. **Loan-to-Income Cliff:** Default rates jump from 12.18% (<=15%) and 20.15% (15–30%) to 69.60% (30–45%) and 75.13% (>45%). `loan_percent_income` is the #1 predictor (26.88% importance).
2. **Grade C-to-D Risk Jump:** Default rates rise from 9.96% (A) to 20.76% (C), then surge to 59.05% (D) and 98.44% (G).
3. **Housing Stability:** Renters default at 31.61%, over 4.2x the rate of outright homeowners (7.49%).
4. **Income & Rate Separation:** Defaulters have lower median income ($41,655 vs. $60,000) and higher median interest rates (13.49% vs. 10.59%).
5. **Intent & Bureau History:** Debt consolidation (28.68%) and medical loans (26.76%) carry nearly double the default rate of venture loans (14.86%); prior bureau defaults double default incidence (37.86% vs. 18.44%).

## Limitations
- Static simulated snapshot lacking macroeconomic indicators and loan origination timestamps.
- 9.56% missing `loan_int_rate` values imputed via global training median rather than grade-conditioned imputation.
- At the default 0.50 cutoff, 347 defaults (24.47%) are missed; cost-sensitive threshold tuning is recommended for conservative lenders.
- Potential socioeconomic proxy bias in housing status and interest rate requires fairness auditing before production use.

## Installation Instructions
```bash
git clone <your-repo-url>
cd credit-risk-boosting-project
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Execution Instructions
1. Download `credit_risk_dataset.csv` into `data/` (see `data/DATASET_INSTRUCTIONS.md`).
2. Run the modular Python pipeline:
   ```bash
   python main.py data/credit_risk_dataset.csv
   ```
3. Or open and run the full notebook:
   ```bash
   jupyter notebook notebooks/Credit_Risk_Boosting_Project.ipynb
   ```
