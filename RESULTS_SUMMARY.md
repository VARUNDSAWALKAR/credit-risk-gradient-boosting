# Model Evaluation & Results Summary

| Model | Test Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 86.41% | 75.74% | 55.71% | 0.6420 | 0.8703 | 0.7183 |
| AdaBoost Classifier | 88.55% | 81.07% | 62.20% | 0.7039 | 0.8924 | 0.7724 |
| Gradient Boosting (Default) | 92.98% | 95.04% | 71.65% | 0.8170 | 0.9308 | 0.8807 |
| HistGradientBoosting | 93.98% | 97.95% | 74.05% | 0.8434 | 0.9507 | 0.9082 |
| **Gradient Boosting (Tuned)** | **94.08%** | **96.66%** | **75.53%** | **0.8480** | **0.9546** | **0.9161** |

- **Best Hyperparameters (`RandomizedSearchCV`, 3-Fold Stratified CV):** `n_estimators=250`, `learning_rate=0.08`, `max_depth=6`, `subsample=0.9`, `min_samples_split=20`, `min_samples_leaf=5` (CV ROC-AUC = 0.9486).
- **Confusion Matrix (6,482 Test Records):** TN = 5,027 | FP = 37 | FN = 347 | TP = 1,071.
