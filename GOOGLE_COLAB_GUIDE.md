# Instructions to Run the Project in Google Colab

Follow these steps to reproduce the entire Credit Risk Boosting notebook in Google Colab:

1. **Open Google Colab:** Go to https://colab.research.google.com and sign in with your Google account.
2. **Upload the Notebook:** Click **File -> Upload notebook** and select `Credit_Risk_Boosting_Project.ipynb`.
3. **Upload the Dataset:**
   - Download `credit_risk_dataset.csv` from https://www.kaggle.com/datasets/laotse/credit-risk-dataset.
   - In Colab's left sidebar, click the **Files** (folder) icon, then click **Upload to session storage**, and upload `credit_risk_dataset.csv` into `/content/`.
   - *(Alternatively, run the Kaggle API cell provided at the top of the notebook using your `kaggle.json` credentials.)*
4. **Verify Packages:** Google Colab pre-installs `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn`. No extra installations are required.
5. **Run All Cells:** Click **Runtime -> Run all** (or press `Ctrl + F9`). Full execution—including 3-fold `RandomizedSearchCV`—completes in approximately **1.5 to 2.5 minutes** on a standard Colab CPU runtime.
6. **Download Outputs:** All generated figures (`*.png`) and `tuned_gradient_boosting.joblib` appear in the Colab Files sidebar and can be downloaded directly.
