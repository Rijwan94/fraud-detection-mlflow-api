"""Step 3 — Compare Stronger Models & Tune Decision Threshold.

Run in PowerShell or Python IDLE (F5):
    python D:\\dev\\fraud-detection-mlflow-api\\step3_compare_and_tune.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

# CELL 1 — Load, dedup, add hour_of_day, chronological 80/20 split
path = r"D:\dev\fraud-detection-mlflow-api\data\raw\creditcard.csv"
credit_card_df = pd.read_csv(path).drop_duplicates().reset_index(drop=True)
credit_card_df["hour_of_day"] = (credit_card_df["Time"] // 3600) % 24
credit_card_df = credit_card_df.sort_values("Time").reset_index(drop=True)

split_idx = int(len(credit_card_df) * 0.80)
train_df = credit_card_df.iloc[:split_idx].copy()
test_df = credit_card_df.iloc[split_idx:].copy()

feature_cols = [c for c in credit_card_df.columns if c != "Class"]
X_train = train_df[feature_cols].copy()
y_train = train_df["Class"].to_numpy()
X_test = test_df[feature_cols].copy()
y_test = test_df["Class"].to_numpy()

# CELL 2 — Fit StandardScaler on Train ONLY (needed for Logistic Regression)
scale_cols = ["Time", "Amount", "hour_of_day"]
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[scale_cols] = scaler.fit_transform(X_train[scale_cols])
X_test_scaled[scale_cols] = scaler.transform(X_test[scale_cols])

# CELL 3 — Train & compare 3 models on the exact same future Test Set
models = {
    "LogisticRegression (baseline)": (
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        True,
    ),
    "RandomForest (balanced)": (
        RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
        False,
    ),
    "HistGradientBoosting (balanced)": (
        HistGradientBoostingClassifier(
            class_weight="balanced",
            max_depth=6,
            learning_rate=0.05,
            max_iter=200,
            random_state=42,
        ),
        False,
    ),
}

print("=== MODEL LEADERBOARD (Chronological Future Test Set) ===")
results = {}
for name, (model, use_scaled) in models.items():
    Xtr = X_train_scaled if use_scaled else X_train
    Xte = X_test_scaled if use_scaled else X_test
    model.fit(Xtr, y_train)
    proba = model.predict_proba(Xte)[:, 1]
    pr_auc = average_precision_score(y_test, proba)
    roc_auc = roc_auc_score(y_test, proba)
    results[name] = (pr_auc, roc_auc, proba)
    print(f"{name:<34} | PR-AUC: {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f}")

# Pick winner by PR-AUC (best metric for extreme imbalance!)
best_name = max(results, key=lambda k: results[k][0])
best_pr, best_roc, best_proba = results[best_name]
print(f"\nWinner by PR-AUC: {best_name} (PR-AUC = {best_pr:.4f})")

# CELL 4 — Tune Decision Threshold (Business Cost Trade-Off)
print(f"\n=== THRESHOLD TUNING FOR: {best_name} ===")
print(f"{'Thresh':>6} | {'Caught(TP)':>10} | {'Missed(FN)':>10} | {'FalseAlarm(FP)':>14} | {'Precision':>9} | {'Recall':>7} | {'F1':>6}")
print("-" * 78)
for thresh in [0.10, 0.30, 0.50, 0.70, 0.85, 0.90, 0.95]:
    pred = (best_proba >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    prec = precision_score(y_test, pred, zero_division=0)
    rec = recall_score(y_test, pred, zero_division=0)
    f1 = f1_score(y_test, pred, zero_division=0)
    print(f"{thresh:>6.2f} | {tp:>10d} | {fn:>10d} | {fp:>14d} | {prec:>9.2f} | {rec:>7.2f} | {f1:>6.2f}")
