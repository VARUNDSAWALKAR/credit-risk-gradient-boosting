"""Data loading, structural cleaning, and leak-free preprocessing pipelines."""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

CAT_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

TARGET_COL = "loan_status"


def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    """Load raw CSV, drop exact duplicates, and remove physically impossible outliers."""
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates().copy()
    df = df[df["person_age"] <= 100].copy()
    df = df[(df["person_emp_length"].isna()) | (df["person_emp_length"] <= 60)].copy()
    return df


def split_data(df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42):
    """Perform stratified 80:20 train-test split prior to imputation/encoding."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def build_tree_preprocessor() -> ColumnTransformer:
    """Leak-free preprocessor for tree-based boosting models (median impute + OHE)."""
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )


def build_linear_preprocessor() -> ColumnTransformer:
    """Leak-free preprocessor for linear baselines (median impute + standard scaling + OHE)."""
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )
