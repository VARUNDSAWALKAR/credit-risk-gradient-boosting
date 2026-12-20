# Viva Questions & Answers — Credit Risk Classification Using Gradient Boosting

1. **What is Boosting, and how does it differ from Bagging (Random Forest)?**
   Boosting trains shallow weak learners *sequentially*, where each new tree focuses on correcting the residual errors of the combined ensemble so far—primarily reducing **bias**. Bagging (Random Forest) trains deep trees *independently in parallel* on bootstrap samples and averages them—primarily reducing **variance**.

2. **How does Gradient Boosting minimize errors mathematically?**
   At iteration *m*, Gradient Boosting computes the negative gradient of the loss function (binary cross-entropy / log-loss for classification) with respect to the current ensemble predictions. For log-loss, this negative gradient equals the pseudo-residual `y_i - p_{i,m-1}`. A new regression tree is fit to these residuals and added to the ensemble scaled by `learning_rate`.

3. **Why did you choose the Kaggle Credit Risk Dataset?**
   It has 32,581 real-world-style loan records across 12 mixed features, genuine data quality defects (165 duplicates, 7 impossible outliers, missing employment lengths and interest rates), realistic 21.82% class imbalance, and strong non-linear feature interactions where Boosting excels.

4. **How did you prevent data leakage during preprocessing?**
   Only row-independent structural cleaning (exact duplicates and impossible values like age 144) was performed before splitting. The stratified 80:20 train-test split happened *before* imputation and encoding. Median imputation (`SimpleImputer`) and `OneHotEncoder` were wrapped inside a scikit-learn `ColumnTransformer` + `Pipeline` fit strictly on `X_train` (and inside each cross-validation fold).

5. **Why is Accuracy alone insufficient for this dataset?**
   Because 78.13% of cleaned loans are Non-Defaults, a trivial classifier predicting "Non-Default" for everyone would score 78.13% accuracy while catching 0% of defaults. Therefore, Precision (96.66%), Recall (75.53%), F1-score (0.8480), ROC-AUC (0.9546), and PR-AUC (0.9161) are essential.

6. **How did Gradient Boosting compare against your baseline and other Boosting models?**
   Tuned Gradient Boosting achieved 94.08% accuracy, 0.8480 F1, and 0.9546 ROC-AUC—beating Logistic Regression (86.41% acc, 0.6420 F1, 0.8703 AUC) by +20.6 F1 points, AdaBoost (0.7039 F1, 0.8924 AUC), Default Gradient Boosting (0.8170 F1, 0.9308 AUC), and slightly edging out HistGradientBoosting (0.8434 F1, 0.9507 AUC).

7. **Explain the role of `learning_rate`, `n_estimators`, `max_depth`, and `subsample`.**
   - `learning_rate` (0.08): Shrinks each tree's contribution; smaller values prevent overfitting but need more trees.
   - `n_estimators` (250): Number of sequential boosting stages.
   - `max_depth` (6): Maximum depth per tree, controlling interaction order; deeper trees capture complex interactions but risk overfitting if unregularized.
   - `subsample` (0.9): Fits each tree on 90% of training rows (Stochastic Gradient Boosting), reducing variance.

8. **Is your final model overfitting?**
   Training accuracy is 95.67% vs. test accuracy 94.08% (a 1.59 percentage-point gap), and 3-fold CV ROC-AUC (0.9486) closely matches test ROC-AUC (0.9546). This indicates strong generalization with only minor train-test optimism typical of depth-6 boosted trees.

9. **What were the most important features driving default predictions?**
   `loan_percent_income` (26.88%), `loan_int_rate` (16.61%), `person_home_ownership_RENT` (14.95%), and `person_income` (14.02%) together account for 72.5% of total predictive importance.

10. **What is the biggest operational limitation, and how would you improve it?**
    At the default 0.50 threshold, the model misses 347 of 1,418 defaults (75.53% recall). In a real bank where a default costs much more than a rejected loan's foregone interest, we would tune the probability threshold downward (e.g., 0.30–0.35), apply probability calibration, and add SHAP reason codes for regulatory explainability.
