# Real-Time Credit Card Fraud Detection (`PR-AUC + Cost Threshold + MLflow + FastAPI + Docker`)

End-to-end imbalanced classification project built on the **Kaggle ULB Credit Card Fraud Detection** dataset (`~284,807` transactions, `~0.17%` fraud).

> **Why this project matters in interviews:** Standard accuracy is useless on `0.17%` fraud (predicting "not fraud" every time gets `99.83%` accuracy!). This project optimizes **Precision-Recall AUC (PR-AUC)** and **business cost thresholds** (false-negative fraud loss vs. false-positive customer friction).

## Architecture Plan

```mermaid
flowchart LR
    A[Kaggle ULB Dataset<br/>data/raw/creditcard.csv] --> B[train.py<br/>Chronological Split + In-Fold Scaler]
    B --> C[Compare Models<br/>LogReg vs. Balanced RF vs. HistGB/XGB]
    C --> D[MLflow Tracking<br/>PR-AUC, ROC-AUC, Cost Threshold]
    D --> E[(models/<br/>best_model + scaler + threshold.json)]
    E --> F[FastAPI /score<br/>Real-Time Fraud Risk API]
```

## Setup Step 1 — Download the Dataset
1. Open https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Click **Download** (unzip `creditcard.csv`).
3. Place the file at:
   `D:\dev\fraud-detection-mlflow-api\data\raw\creditcard.csv`
