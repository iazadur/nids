"""
NSL-KDD Data Preprocessing Pipeline for Network Intrusion Detection System (NIDS).

Responsibilities:
1. Ensure raw NSL-KDD datasets (KDDTrain+.txt, KDDTest+.txt) exist in `data/`
   (automatically downloads from a public GitHub mirror if missing).
2. Attach the standard 43 NSL-KDD column names (41 features + attack_type + difficulty_level).
3. Drop `difficulty_level`, handle missing and duplicate values, and map `attack_type`
   to binary target `label` (0 = Normal, 1 = Attack).
4. Fit a reusable scikit-learn `ColumnTransformer` (OneHotEncoder for categorical
   features + median imputation for numeric features) on the training set only to
   prevent data leakage.
5. Save cleaned train/test CSV splits, encoded numpy splits, fitted preprocessor
   (`models/preprocessor.pkl`), and UI feature metadata (`models/feature_metadata.json`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"

DATASET_URLS: Dict[str, str] = {
    "KDDTrain+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
    "KDDTest+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
}

# Standard 43 NSL-KDD columns: 41 features + attack_type + difficulty_level
NSL_KDD_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "attack_type",
    "difficulty_level",
]

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]
FEATURE_COLUMNS = NSL_KDD_COLUMNS[:-2]  # 41 input features
NUMERIC_FEATURES = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]


# ---------------------------------------------------------------------------
# Dataset Download & Loading
# ---------------------------------------------------------------------------
def download_datasets(data_dir: Path = DATA_DIR) -> Tuple[Path, Path]:
    """Download NSL-KDD train and test files if they are not already present."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for filename, url in DATASET_URLS.items():
        dest = data_dir / filename
        if not dest.exists() or dest.stat().st_size == 0:
            print(f"[INFO] Downloading {filename} from {url} ...")
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            print(f"[INFO] Saved {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
        paths[filename] = dest
    return paths["KDDTrain+.txt"], paths["KDDTest+.txt"]


def load_raw_dataset(filepath: Path) -> pd.DataFrame:
    """Load an NSL-KDD text file and attach the 43 standard column names."""
    df = pd.read_csv(filepath, header=None, names=NSL_KDD_COLUMNS)
    return df


# ---------------------------------------------------------------------------
# Cleaning & Labeling
# ---------------------------------------------------------------------------
def clean_dataframe(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Drop difficulty_level, clean missing/duplicate rows, and add binary label."""
    df = df.copy()
    initial_rows = len(df)

    # 1. Drop difficulty_level
    if "difficulty_level" in df.columns:
        df = df.drop(columns=["difficulty_level"])

    # 2. Strip whitespace from string columns
    for col in CATEGORICAL_FEATURES + ["attack_type"]:
        df[col] = df[col].astype(str).str.strip()

    # 3. Ensure numeric columns are strictly numeric (coerce invalid strings to NaN)
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 4. Handle missing values
    missing_total = int(df.isna().sum().sum())
    if missing_total > 0:
        df = df.dropna(subset=["attack_type"])
        for col in NUMERIC_FEATURES:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
        for col in CATEGORICAL_FEATURES:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].mode().iloc[0])

    # 5. Drop exact duplicate rows
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # 6. Binary target: 0 = Normal, 1 = Attack
    df["label"] = (df["attack_type"].str.lower() != "normal").astype(int)

    print(
        f"[{split_name}] Initial rows: {initial_rows:,} | "
        f"Missing values handled: {missing_total:,} | "
        f"Duplicates removed: {dup_count:,} | "
        f"Final rows: {len(df):,}"
    )
    return df


# ---------------------------------------------------------------------------
# Feature Transformation Pipeline
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """Build a reusable ColumnTransformer for NSL-KDD features."""
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
            ("num", numeric_pipeline, NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def extract_feature_metadata(train_df: pd.DataFrame, encoded_feature_names: list[str]) -> dict:
    """Capture feature defaults and categories for Streamlit inference UI."""
    categorical_options = {
        col: sorted(train_df[col].dropna().unique().tolist())
        for col in CATEGORICAL_FEATURES
    }
    numeric_stats = {}
    for col in NUMERIC_FEATURES:
        series = train_df[col]
        numeric_stats[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "mean": float(series.mean()),
            "is_int": bool(pd.api.types.is_integer_dtype(series)),
        }
    return {
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_options": categorical_options,
        "numeric_stats": numeric_stats,
        "encoded_feature_names": encoded_feature_names,
    }


# ---------------------------------------------------------------------------
# Summary Reporting
# ---------------------------------------------------------------------------
def print_summary(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_train_enc: np.ndarray,
    X_test_enc: np.ndarray,
    encoded_feature_names: list[str],
) -> None:
    """Print a clean, lab-report-ready summary of dataset shapes, balance, and features."""
    print("\n" + "=" * 72)
    print("NSL-KDD PREPROCESSING SUMMARY")
    print("=" * 72)

    print("\n1. Dataset Shapes:")
    print(f"   - Train (cleaned raw features): {train_df[FEATURE_COLUMNS].shape}")
    print(f"   - Test  (cleaned raw features): {test_df[FEATURE_COLUMNS].shape}")
    print(f"   - Train (encoded matrix)      : {X_train_enc.shape}")
    print(f"   - Test  (encoded matrix)      : {X_test_enc.shape}")

    print("\n2. Class Balance (0 = Normal, 1 = Attack):")
    for name, df in [("Train", train_df), ("Test ", test_df)]:
        counts = df["label"].value_counts().sort_index()
        normal_cnt = int(counts.get(0, 0))
        attack_cnt = int(counts.get(1, 0))
        total = len(df)
        print(
            f"   - {name}: Normal = {normal_cnt:>6,} ({normal_cnt / total * 100:5.2f}%) | "
            f"Attack = {attack_cnt:>6,} ({attack_cnt / total * 100:5.2f}%) | "
            f"Total = {total:>6,}"
        )

    print("\n3. Feature Types:")
    print(f"   - Total raw input features : {len(FEATURE_COLUMNS)}")
    print(f"   - Categorical features ({len(CATEGORICAL_FEATURES)}) : {', '.join(CATEGORICAL_FEATURES)}")
    for col in CATEGORICAL_FEATURES:
        n_train = train_df[col].nunique()
        n_test = test_df[col].nunique()
        print(f"       * {col:<15}: {n_train:>2} unique in train, {n_test:>2} unique in test")
    print(f"   - Numeric features ({len(NUMERIC_FEATURES)})    : int/float network traffic metrics")
    print(f"   - Encoded feature count    : {len(encoded_feature_names)}")
    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# Main Pipeline Execution
# ---------------------------------------------------------------------------
def run_preprocessing() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_path, test_path = download_datasets(DATA_DIR)

    print("[INFO] Loading raw NSL-KDD datasets...")
    train_raw = load_raw_dataset(train_path)
    test_raw = load_raw_dataset(test_path)

    print("[INFO] Cleaning datasets and generating binary labels...")
    train_clean = clean_dataframe(train_raw, "Train")
    test_clean = clean_dataframe(test_raw, "Test ")

    X_train = train_clean[FEATURE_COLUMNS]
    y_train = train_clean["label"].to_numpy(dtype=np.int64)
    X_test = test_clean[FEATURE_COLUMNS]
    y_test = test_clean["label"].to_numpy(dtype=np.int64)

    print("[INFO] Fitting ColumnTransformer on training data...")
    preprocessor = build_preprocessor()
    X_train_encoded = preprocessor.fit_transform(X_train)
    X_test_encoded = preprocessor.transform(X_test)
    encoded_feature_names = preprocessor.get_feature_names_out().tolist()

    # Save cleaned CSV splits (retaining attack_type + label for EDA and inspection)
    train_csv_path = PROCESSED_DIR / "train_clean.csv"
    test_csv_path = PROCESSED_DIR / "test_clean.csv"
    train_clean.to_csv(train_csv_path, index=False)
    test_clean.to_csv(test_csv_path, index=False)

    # Save encoded numpy arrays for fast model training
    np.savez_compressed(
        PROCESSED_DIR / "encoded_splits.npz",
        X_train=X_train_encoded.astype(np.float32),
        y_train=y_train,
        X_test=X_test_encoded.astype(np.float32),
        y_test=y_test,
        feature_names=np.array(encoded_feature_names, dtype=object),
    )

    # Save reusable preprocessor and metadata for notebooks & Streamlit app
    preprocessor_path = MODELS_DIR / "preprocessor.pkl"
    joblib.dump(preprocessor, preprocessor_path)

    metadata = extract_feature_metadata(train_clean, encoded_feature_names)
    metadata_path = MODELS_DIR / "feature_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print_summary(
        train_clean,
        test_clean,
        X_train_encoded,
        X_test_encoded,
        encoded_feature_names,
    )

    print("[INFO] Saved artifacts:")
    print(f"   - {train_csv_path}")
    print(f"   - {test_csv_path}")
    print(f"   - {PROCESSED_DIR / 'encoded_splits.npz'}")
    print(f"   - {preprocessor_path}")
    print(f"   - {metadata_path}")


if __name__ == "__main__":
    run_preprocessing()
