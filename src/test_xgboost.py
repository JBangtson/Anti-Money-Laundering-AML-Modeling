"""Evaluate the XGBClassifier trained by training_xgboost.py on its held-out test set."""

import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from training_xgboost import MODEL_PATH, OUTPUT_DIR, TARGET_COL, TEST_SET_PATH, transform


def plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay(cm, display_labels=["Legitimate", "Laundering"]).plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title("XGBoost confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "xgb_confusion_matrix.png"), dpi=150)
    plt.close(fig)


def plot_roc_curve(y_test, scores):
    fpr, tpr, _ = roc_curve(y_test, scores)
    auc = roc_auc_score(y_test, scores)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"XGBoost (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "xgb_roc_curve.png"), dpi=150)
    plt.close(fig)
    return auc


def plot_pr_curve(y_test, scores):
    precision, recall, _ = precision_recall_curve(y_test, scores)
    ap = average_precision_score(y_test, scores)
    base_rate = y_test.mean()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision, label=f"XGBoost (AP = {ap:.3f})")
    ax.axhline(base_rate, color="k", linestyle="--", label=f"Chance (base rate = {base_rate:.4f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "xgb_pr_curve.png"), dpi=150)
    plt.close(fig)
    return ap


def main():
    print(f"Loading model bundle from {MODEL_PATH}...")
    bundle = joblib.load(MODEL_PATH)
    encoder, model = bundle["encoder"], bundle["model"]

    print(f"Loading held-out test set from {TEST_SET_PATH}...")
    test_df = pd.read_parquet(TEST_SET_PATH)
    n_laundering = int(test_df[TARGET_COL].sum())
    print(f"Test set: {len(test_df):,} rows ({n_laundering:,} laundering / {len(test_df) - n_laundering:,} legitimate)")

    X_test = transform(encoder, test_df)
    y_test = test_df[TARGET_COL]

    THRESHOLD = 0.1

    scores = model.predict_proba(X_test)[:, 1]
    y_pred = (scores >= THRESHOLD).astype(int)

    print("\n=== Classification report (held-out test set) ===")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Laundering"], digits=3))

    roc_auc = plot_roc_curve(y_test, scores)
    pr_auc = plot_pr_curve(y_test, scores)
    plot_confusion_matrix(y_test, y_pred)

    print(f"ROC-AUC: {roc_auc:.3f}")
    print(f"Average precision (PR-AUC): {pr_auc:.3f}  (compare to base rate {y_test.mean():.4f})")
    print(f"\nPlots saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
