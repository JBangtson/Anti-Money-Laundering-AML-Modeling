"""Train an XGBClassifier on an undersampled SAML-D training set and persist
the model + held-out test set for evaluation."""

import os

import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils import resample
from xgboost import XGBClassifier, plot_importance

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "..", "data", "SAML-D-feature-engineered.csv")
OUTPUT_DIR = os.path.join(HERE, "..", "outputs")
MODEL_PATH = os.path.join(OUTPUT_DIR, "xgb_model.joblib")
TEST_SET_PATH = os.path.join(OUTPUT_DIR, "xgb_test_set.parquet")

TARGET_COL = "Is_laundering"

RANDOM_STATE = 42
CHUNK_SIZE = 200_000
TEST_FRACTION = 0.8
UNDERSAMPLE_RATIO = 10  # majority:minority in training set

CATEGORICAL_COLS = [
    "Payment_currency",
    "Received_currency",
    "Sender_bank_location",
    "Receiver_bank_location",
    "Payment_type",
]
NUMERIC_COLS = [
    "Amount_log",
    "Hour_sin", "Hour_cos",
    "Dow_sin", "Dow_cos",
    "Month_sin", "Month_cos",
    "txn_count_acct",       # log1p of per-account total transaction count (velocity proxy)
    "amount_zscore",        # per-account amount z-score, clipped to [-5, 5]
    "is_round",             # 1 if Amount % 1000 == 0 (structuring signal)
    "is_new_relationship",
    "amount_change",
    "daily_receiver_account_count",
    "hourly_receiver_account_count",
    "daily_sender_txn_count",
    "hourly_sender_txn_count",
]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS


def engineer_features(df):
    extra = [c for c in ["Laundering_type"] if c in df.columns]
    return df[FEATURE_COLS + [TARGET_COL] + extra]


def read_chunks():
    return pd.read_csv(DATA_PATH, chunksize=CHUNK_SIZE)


def fit_preprocessors():
    """First pass: collect OHE categories across all chunks, then fit the encoder."""
    seen_categories = {col: set() for col in CATEGORICAL_COLS}
    first_chunk = None

    for chunk in read_chunks():
        engineered = engineer_features(chunk)
        for col in CATEGORICAL_COLS:
            seen_categories[col].update(engineered[col].unique())
        if first_chunk is None:
            first_chunk = engineered

    encoder = OneHotEncoder(
        categories=[sorted(seen_categories[col]) for col in CATEGORICAL_COLS],
        handle_unknown="ignore",
        sparse_output=True,
    )
    encoder.fit(first_chunk[CATEGORICAL_COLS])
    return encoder


def transform(encoder, df):
    numeric = sp.csr_matrix(df[NUMERIC_COLS].values.astype(np.float32))
    categorical = encoder.transform(df[CATEGORICAL_COLS])
    return sp.hstack([numeric, categorical], format="csr")


def collect_train_test(encoder):
    """Single pass: split into train/test, transform, return arrays.
    Test rows are kept as a raw DataFrame (no undersampling).
    Train rows are collected, undersampled, then split into fit/val before returning."""
    train_rows = []
    test_rows = []

    for i, chunk in enumerate(read_chunks()):
        engineered = engineer_features(chunk)
        is_test = np.random.default_rng(RANDOM_STATE + i).random(len(engineered)) < TEST_FRACTION
        test_rows.append(engineered[is_test])
        train_rows.append(engineered[~is_test])

    test_df = pd.concat(test_rows, ignore_index=True)
    train_df = pd.concat(train_rows, ignore_index=True)

    print(f"Raw train set: {len(train_df):,} rows "
          f"({int(train_df[TARGET_COL].sum()):,} laundering)")

    minority = train_df[train_df[TARGET_COL] == 1]
    majority = train_df[train_df[TARGET_COL] == 0]

    majority_down = resample(
        majority,
        n_samples=len(minority) * UNDERSAMPLE_RATIO,
        random_state=RANDOM_STATE,
        replace=False,
    )

    train_balanced = pd.concat([minority, majority_down]).sample(
        frac=1, random_state=RANDOM_STATE
    )

    print(f"Balanced train set: {len(train_balanced):,} rows "
          f"({int(train_balanced[TARGET_COL].sum()):,} laundering) "
          f"— ratio 1:{UNDERSAMPLE_RATIO}")

    X_train = transform(encoder, train_balanced)
    y_train = train_balanced[TARGET_COL].values

    X_train_fit, X_val, y_train_fit, y_val = train_test_split(
        X_train, y_train,
        test_size=0.1,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )

    return X_train_fit, y_train_fit, X_val, y_val, test_df


def train(encoder, pos_weight):
    X_train, y_train, X_val, y_val, test_df = collect_train_test(encoder)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        device="cuda",
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=20,
        random_state=RANDOM_STATE,
    )

    print("Fitting XGBClassifier on balanced training set...")
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=50)

    fig, ax = plt.subplots(figsize=(8, 6))
    plot_importance(model, ax=ax, max_num_features=15, importance_type="gain")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "xgb_feature_importance.png"), dpi=150)
    plt.close(fig)

    return model, test_df


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Pass 1/2: fitting OneHotEncoder...")
    encoder = fit_preprocessors()

    print("Pass 2/2: collecting data, undersampling, fitting XGBClassifier...")
    model, test_df = train(encoder)

    print(f"Held-out test set: {len(test_df):,} rows "
          f"({int(test_df[TARGET_COL].sum()):,} laundering)")

    joblib.dump({"encoder": encoder, "model": model}, MODEL_PATH)
    test_df.to_parquet(TEST_SET_PATH, index=False)
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved test set to {TEST_SET_PATH}")


if __name__ == "__main__":
    main()
