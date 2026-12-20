"""Inference utility for scoring new loan applications with the trained pipeline."""
import joblib
import pandas as pd


def predict_applicant(model_path: str, applicant: dict, threshold: float = 0.50) -> dict:
    """Predict default probability and class label for a single loan applicant."""
    model = joblib.load(model_path)
    df = pd.DataFrame([applicant])
    prob = float(model.predict_proba(df)[0, 1])
    pred = int(prob >= threshold)
    risk_band = "High Risk" if prob >= 0.50 else ("Moderate Risk" if prob >= 0.25 else "Low Risk")
    return {
        "default_probability": round(prob, 4),
        "predicted_class": pred,
        "prediction_label": "Default (1)" if pred == 1 else "Non-Default (0)",
        "risk_band": risk_band,
    }


if __name__ == "__main__":
    sample = {
        "person_age": 26,
        "person_income": 42000,
        "person_home_ownership": "RENT",
        "person_emp_length": 3.0,
        "loan_intent": "DEBTCONSOLIDATION",
        "loan_grade": "D",
        "loan_amnt": 14000,
        "loan_int_rate": 15.2,
        "loan_percent_income": 0.33,
        "cb_person_default_on_file": "Y",
        "cb_person_cred_hist_length": 4,
    }
    print("Sample input:", sample)
