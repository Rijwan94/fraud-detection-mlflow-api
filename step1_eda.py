# CELL 1 — Import library & load dataset
import pandas as pd

path = r"D:\dev\fraud-detection-mlflow-api\data\raw\creditcard.csv"
credit_card_df = pd.read_csv(path)
print("Loaded successfully!")

# CELL 2 — Size of dataset (rows, columns)
print("\nShape:", credit_card_df.shape)

# CELL 3 — Column names & data types (nature of data)
print("\nColumn names:", list(credit_card_df.columns))
print("\nData types:\n", credit_card_df.dtypes)

# CELL 4 — Peek at first 5 rows
print("\nFirst 5 rows:\n", credit_card_df.head())

# CELL 5 — Check missing values (nulls)
print("\nMissing values per column:\n", credit_card_df.isna().sum())
print("Total missing:", credit_card_df.isna().sum().sum())

# CELL 6 — Check exact duplicate rows
print("\nExact duplicate rows:", credit_card_df.duplicated().sum())
# View a few duplicate rows
print(credit_card_df[credit_card_df.duplicated(keep=False)].head(6))

# CELL 7 — Target distribution (0 = Normal, 1 = Fraud)
print("\nClass counts:\n", credit_card_df["Class"].value_counts())
print("\nClass percentage (%):\n", (credit_card_df["Class"].value_counts(normalize=True) * 100).round(4))

# CELL 8 — Summary stats of Time & Amount (Normal vs Fraud)
print("\nTime range (seconds):", credit_card_df["Time"].min(), "to", credit_card_df["Time"].max())
print("\nAmount summary (Normal vs Fraud):\n", credit_card_df.groupby("Class")["Amount"].describe())
