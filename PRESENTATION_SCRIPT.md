# 5–7 Minute Presentation Script — Credit Risk Classification Using Gradient Boosting

**Target Duration:** ~6 minutes (~800 words at ~135 words/minute)

---

### Slide 1: Title & Problem Motivation (0:00 – 0:50)
"Good morning/afternoon everyone. I am Varun D Sawalkar, and today I'm presenting my AI Minor Project 5: **Credit Risk Classification Using Gradient Boosting**.

Every time a bank or fintech lender approves a personal loan, it faces a core risk-return trade-off: approving a borrower who later defaults causes direct capital loss, while rejecting a reliable borrower loses interest income and restricts financial access. Traditional linear credit scorecards struggle when risk jumps sharply across combinations of factors—like debt burden, interest rate, and housing status. In this project, I built a complete, leak-free Boosting pipeline to predict binary loan default (`loan_status`) from historical credit bureau and application records."

### Slide 2: Dataset & Exploratory Data Analysis (0:50 – 2:00)
"I selected the publicly available **Credit Risk Dataset** from Kaggle under the CC BY-SA 4.0 license, containing **32,581 rows and 12 columns**—7 numerical features, 4 categorical features, and the binary target `loan_status`, where 21.82% of loans are defaults.

During Exploratory Data Analysis, I uncovered both clear data quality issues and striking risk patterns:
- First, the raw data had **165 exact duplicate rows**, missing values in employment length (2.75%) and interest rate (9.56%), and **7 physically impossible outliers**—such as a 144-year-old applicant and a 22-year-old with 123 years of employment.
- Second, default risk is highly non-linear: default rates jump from 12.2% when a loan is under 15% of income to **69.6%** between 30% and 45%, and **75.1%** above 45%. Similarly, default rates triple between Loan Grade C (20.8%) and Grade D (59.1%), and renters default at **31.6%**—over four times the rate of homeowners (7.5%)."

### Slide 3: Leakage-Free Cleaning & Preprocessing (2:00 – 2:55)
"To prepare the data cleanly without introducing data leakage, I removed the 165 duplicates and 7 impossible outliers, leaving **32,409 valid records**.

Crucially, I performed a **stratified 80:20 train-test split** *before* any imputation or encoding—yielding 25,927 training rows and 6,482 test rows, each with an identical 21.87% default rate. Inside a scikit-learn `ColumnTransformer` and `Pipeline`, missing numerical values were imputed using training-fold medians (4.0 years and 10.99%) and categorical variables were one-hot encoded strictly on training data."

### Slide 4: Boosting Algorithm & Hyperparameter Tuning (2:55 – 4:05)
"For modeling, I chose scikit-learn's **Gradient Boosting Classifier**. Unlike Random Forest, which grows trees independently in parallel, Gradient Boosting builds shallow trees sequentially—each new tree fits the pseudo-residuals, or negative gradients of the log-loss, left behind by earlier trees.

I tuned six hyperparameters using 3-fold stratified `RandomizedSearchCV` optimizing ROC-AUC: `n_estimators=250`, `learning_rate=0.08`, `max_depth=6`, `subsample=0.9`, `min_samples_split=20`, and `min_samples_leaf=5`. Stochastic subsampling at 90% and minimum leaf constraints kept deeper depth-6 trees from overfitting."

### Slide 5: Model Evaluation & Feature Importance (4:05 – 5:15)
"On the 6,482 held-out test loans, the **Tuned Gradient Boosting model achieved 94.08% accuracy, 96.66% precision, 75.53% recall, 0.8480 F1-score, and 0.9546 ROC-AUC**.

Comparing against our benchmarks: it improved F1-score by **+20.6 percentage points** over Logistic Regression (0.6420), beat AdaBoost (0.7039) and Default Gradient Boosting (0.8170), and slightly outperformed HistGradientBoosting (0.8434). Out of 5,064 non-defaulters, it produced only 37 false alarms while catching 1,071 of 1,418 defaults. Training accuracy (95.67%) vs. test accuracy (94.08%) shows a modest 1.59 percentage-point gap, confirming strong generalization.

Feature importance confirms four variables drive **72.5%** of predictions: loan-to-income ratio (26.9%), interest rate (16.6%), renter status (15.0%), and annual income (14.0%)."

### Slide 6: Limitations, Conclusion & Next Steps (5:15 – 6:00)
"To be transparent about limitations: this dataset is a static snapshot without macroeconomic indicators, 9.56% of interest rates were median-imputed, and 347 defaults were missed at the default 0.50 cutoff. In production, I would apply cost-sensitive threshold tuning, grade-conditioned imputation, and SHAP explainability for fair lending compliance.

Overall, this project demonstrates how careful data cleaning, leakage-free pipelines, and tuned Gradient Boosting turn raw credit bureau records into a highly accurate, interpretable credit risk model. Thank you—I'm happy to take your questions."
