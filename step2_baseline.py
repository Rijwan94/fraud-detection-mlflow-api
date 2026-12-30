"""Step 2 — Clean Preprocessing, Chronological Split & Baseline Model.

Run in Python IDLE (F5) or PowerShell:
    python D:\\dev\\fraud-detection-mlflow-api\\step2_baseline.py
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

# CELL 1 — Load data & drop exact duplicates (all 31 columns)
path = r"D:\dev\fraud-detection-mlflow-api\data\raw\creditcard.csv"
credit_card_df = pd.read_csv(path)
before = len(credit_card_df)
credit_card_df = credit_card_df.drop_duplicates().reset_index(drop=True)
print(f"Rows before dedup: {before} | After dedup: {len(credit_card_df)} (removed {before - len(credit_card_df)})")

# CELL 2 — Feature engineering: convert seconds -> hour of day (0..23)
credit_card_df["hour_of_day"] = (credit_card_df["Time"] // 3600) % 24

# CELL 3 — Chronological 80/20 split (sort by Time: past -> future)
credit_card_df = credit_card_df.sort_values("Time").reset_index(drop=True)
split_idx = int(len(credit_card_df) * 0.80)

train_df = credit_card_df.iloc[:split_idx].copy()
test_df = credit_card_df.iloc[split_idx:].copy()

feature_cols = [c for c in credit_card_df.columns if c != "Class"]
X_train = train_df[feature_cols].copy()
y_train = train_df["Class"].to_numpy()
X_test = test_df[feature_cols].copy()
y_test = test_df["Class"].to_numpy()

print(f"\nTrain shape: {X_train.shape} | Fraud count: {y_train.sum()} ({y_train.mean()*100:.4f}%)")
print(f"Test  shape: {X_test.shape} | Fraud count: {y_test.sum()} ({y_test.mean()*100:.4f}%)")

# CELL 4 — Scale non-PCA columns STRICTLY on Train (zero leakage!)
scale_cols = ["Time", "Amount", "hour_of_day"]
scaler = StandardScaler()
X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
X_test[scale_cols] = scaler.transform(X_test[scale_cols])

# CELL 5 — Train Baseline Logistic Regression (class_weight="balanced")
baseline_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42,
)
baseline_model.fit(X_train, y_train)

# Predict probabilities (0.0 to 1.0) & default class at threshold 0.50
y_proba = baseline_model.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.50).astype(int)

# CELL 6 — Honest Evaluation (PR-AUC, ROC-AUC, Confusion Matrix)
pr_auc = average_precision_score(y_test, y_proba)
roc_auc = roc_auc_score(y_test, y_proba)
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

print("\n=== BASELINE LOGISTIC REGRESSION (Test Set, threshold=0.50) ===")
print(f"PR-AUC  (main metric for imbalanced fraud): {pr_auc:.4f}")
print(f"ROC-AUC (reference):                        {roc_auc:.4f}")
print(f"Confusion Matrix -> TN: {tn} | FP (false alarms): {fp} | FN (missed fraud): {fn} | TP (caught fraud): {tp}")
print("\nDetailed Report:\n", classification_report(y_test, y_pred, target_names=["Normal (0)", "Fraud (1)"]))

# Compare against dummy "always predict Normal" model
dummy_acc = (y_test == 0).mean() * 100
print(f"Dummy model (always guess Normal) -> Accuracy: {dummy_acc:.2f}% | Frauds caught: 0 / {y_test.sum()}")
