"""Train baseline and boosting models, including tuned GradientBoostingClassifier."""
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from src.data_preprocessing import build_tree_preprocessor, build_linear_preprocessor


def train_benchmark_models(X_train, y_train, random_state: int = 42) -> dict:
    """Train baseline Logistic Regression and boosting variants for comparison."""
    models = {
        "Logistic Regression (Baseline)": Pipeline([
            ("prep", build_linear_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]),
        "AdaBoost Classifier": Pipeline([
            ("prep", build_tree_preprocessor()),
            ("clf", AdaBoostClassifier(n_estimators=100, learning_rate=0.8, random_state=random_state)),
        ]),
        "Gradient Boosting (Default)": Pipeline([
            ("prep", build_tree_preprocessor()),
            ("clf", GradientBoostingClassifier(random_state=random_state)),
        ]),
        "HistGradientBoosting": Pipeline([
            ("prep", build_tree_preprocessor()),
            ("clf", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_depth=6, random_state=random_state)),
        ]),
    }
    for pipe in models.values():
        pipe.fit(X_train, y_train)
    return models


def tune_gradient_boosting(X_train, y_train, random_state: int = 42):
    """Tune GradientBoostingClassifier via 3-fold stratified RandomizedSearchCV."""
    gb_pipe = Pipeline([
        ("prep", build_tree_preprocessor()),
        ("clf", GradientBoostingClassifier(random_state=random_state)),
    ])
    param_dist = {
        "clf__n_estimators": [150, 200, 250],
        "clf__learning_rate": [0.05, 0.08, 0.10],
        "clf__max_depth": [4, 5, 6],
        "clf__subsample": [0.8, 0.9, 1.0],
        "clf__min_samples_split": [10, 20],
        "clf__min_samples_leaf": [5, 10],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        gb_pipe,
        param_distributions=param_dist,
        n_iter=10,
        scoring="roc_auc",
        cv=cv,
        random_state=random_state,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def save_model(model, path: str) -> None:
    joblib.dump(model, path)
