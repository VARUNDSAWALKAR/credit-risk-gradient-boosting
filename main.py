"""End-to-end entry point for training and evaluating the Credit Risk Boosting pipeline."""
import json
import os
import sys
from src.data_preprocessing import load_and_clean_data, split_data
from src.train_model import train_benchmark_models, tune_gradient_boosting, save_model
from src.evaluate_model import evaluate_classifier


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/credit_risk_dataset.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. See data/DATASET_INSTRUCTIONS.md to download it."
        )

    df = load_and_clean_data(csv_path)
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Cleaned rows: {len(df):,} | Train: {len(X_train):,} | Test: {len(X_test):,}")

    models = train_benchmark_models(X_train, y_train)
    best_gb, best_params, cv_auc = tune_gradient_boosting(X_train, y_train)
    models["Gradient Boosting (Tuned)"] = best_gb

    summary = {}
    for name, pipe in models.items():
        metrics = evaluate_classifier(pipe, X_train, y_train, X_test, y_test)
        summary[name] = metrics
        print(f"{name:32s} | Acc={metrics['accuracy']:.4f} | F1={metrics['f1_score']:.4f} | ROC-AUC={metrics['roc_auc']:.4f}")

    os.makedirs("outputs", exist_ok=True)
    save_model(best_gb, "outputs/tuned_gradient_boosting.joblib")
    with open("outputs/metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump({"best_params": best_params, "cv_roc_auc": cv_auc, "models": summary}, f, indent=2)
    print("Saved model and outputs/metrics_summary.json")


if __name__ == "__main__":
    main()
