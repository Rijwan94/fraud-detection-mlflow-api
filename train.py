"""Train & export the winning leak-free Credit Card Fraud RandomForest model.

Outputs:
- models/fraud_rf.pkl
- models/model_meta.json
- tests/test_fixture.json (real held-out fraud + normal sample rows for parity tests)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = Path(__file__).resolve().parent
RAW_CSV = BASE_DIR / "data" / "raw" / "creditcard.csv"
MODELS_DIR = BASE_DIR / "models"
TESTS_DIR = BASE_DIR / "tests"

OTP_THRESHOLD = 0.10
BLOCK_THRESHOLD = 0.30


def tier_for(prob: float) -> str:
    if prob >= BLOCK_THRESHOLD:
        return "BLOCK"
    if prob >= OTP_THRESHOLD:
        return "OTP_CHECK"
    return "APPROVE"


def main() -> None:
    df = pd.read_csv(RAW_CSV).drop_duplicates().reset_index(drop=True)
    df["hour_of_day"] = (df["Time"] // 3600) % 24
    df = df.sort_values("Time").reset_index(drop=True)

    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    feature_cols = [c for c in df.columns if c != "Class"]
    X_train = train_df[feature_cols]
    y_train = train_df["Class"].to_numpy()
    X_test = test_df[feature_cols]
    y_test = test_df["Class"].to_numpy()

    model = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)[:, 1]
    pr_auc = float(average_precision_score(y_test, y_proba))
    roc_auc = float(roc_auc_score(y_test, y_proba))

    metrics_by_thresh = {}
    for thresh in (OTP_THRESHOLD, BLOCK_THRESHOLD):
        pred = (y_proba >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        metrics_by_thresh[f"{thresh:.2f}"] = {
            "tp": int(tp),
            "fn": int(fn),
            "fp": int(fp),
            "tn": int(tn),
            "total_alarms": int(tp + fp),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TESTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODELS_DIR / "fraud_rf.pkl", compress=3)

    meta = {
        "model_name": "RandomForestClassifier (balanced_subsample)",
        "sklearn_version": sklearn.__version__,
        "feature_columns": feature_cols,
        "thresholds": {
            "otp_check": OTP_THRESHOLD,
            "block": BLOCK_THRESHOLD,
        },
        "dataset": {
            "rows_dedup": int(len(df)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "test_fraud_count": int(y_test.sum()),
        },
        "metrics": {
            "pr_auc": round(pr_auc, 4),
            "roc_auc": round(roc_auc, 4),
            "by_threshold": metrics_by_thresh,
        },
    }
    (MODELS_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Save 1 real normal row + 1 real high-score fraud row from Test Set for parity tests
    normal_idx = int((y_proba < 0.01).nonzero()[0][0])
    fraud_candidates = (y_test == 1).nonzero()[0]
    best_fraud_idx = int(fraud_candidates[y_proba[fraud_candidates].argmax()])

    def make_sample(idx: int) -> dict:
        row = X_test.iloc[idx]
        prob = float(y_proba[idx])
        return {
            "actual_class": int(y_test[idx]),
            "expected_probability": prob,
            "expected_tier": tier_for(prob),
            "features": {col: round(float(row[col]), 6) for col in feature_cols},
        }

    fixture = {
        "normal_sample": make_sample(normal_idx),
        "fraud_sample": make_sample(best_fraud_idx),
    }
    (TESTS_DIR / "test_fixture.json").write_text(json.dumps(fixture, indent=2), encoding="utf-8")

    print(f"Saved model -> {MODELS_DIR / 'fraud_rf.pkl'}")
    print(f"PR-AUC: {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f}")
    print("Thresholds:", json.dumps(metrics_by_thresh, indent=2))


if __name__ == "__main__":
    main()
