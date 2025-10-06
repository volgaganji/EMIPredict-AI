
"""
Create cleaned/processed dataset and train/val/test splits.
Put this file at: src/features_and_splits.py
Run: python src/features_and_splits.py
"""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


ROOT = Path.cwd()  
RAW = ROOT / "data" / "raw" / "emi_prediction_dataset.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "data" / "splits"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def to_num(col):
    """
    Convert a Series to numeric:
    - Cast to str, strip currency symbols and commas
    - Keep digits, dot and minus sign
    - Convert to numeric, invalid -> NaN
    """
    
    s = col.fillna("").astype(str)
    
    s = s.str.replace(r"[^0-9.\-]", "", regex=True)
    s = s.replace("", np.nan)
    return pd.to_numeric(s, errors="coerce")


def load_input():
    """
    Load existing processed file if present else raw file.
    """
    processed_file = PROCESSED_DIR / "emi_cleaned.csv"
    if processed_file.exists():
        print("Loading already-processed file:", processed_file)
        return pd.read_csv(processed_file)
    else:
        if not RAW.exists():
            raise FileNotFoundError(f"Raw file not found at {RAW}. Put your raw CSV at this path.")
        print("Loading raw file:", RAW)
        return pd.read_csv(RAW)


def run_pipeline():
    df = load_input()
    print("Initial rows:", len(df))

    print("Columns found:", list(df.columns)[:50])

    numeric_cols = [
        "monthly_salary",
        "current_emi_amount",
        "requested_amount",
        "monthly_rent",
        "bank_balance",
        "credit_score",
        "school_fees",
        "college_fees",
        "travel_expenses",
        "groceries_utilities",
        "other_monthly_expenses",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = to_num(df[col])

    if "monthly_salary" not in df.columns:
        for alt in ["salary", "monthly_income", "monthly_salary_inr"]:
            if alt in df.columns:
                df["monthly_salary"] = to_num(df[alt])
                print(f"Mapped {alt} -> monthly_salary")
                break

    if "current_emi_amount" in df.columns:
        df["current_emi_amount"] = df["current_emi_amount"].fillna(0)

    if "monthly_salary" in df.columns:
        df["monthly_salary"] = df["monthly_salary"].fillna(0)

    if "credit_score" in df.columns:
        df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

    if "age" in df.columns:
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
        df["age"] = df["age"].fillna(30)
        df["age"] = df["age"].clip(lower=18, upper=100).astype(int)

    if ("current_emi_amount" in df.columns) and ("monthly_salary" in df.columns):
        df["debt_to_income"] = df["current_emi_amount"] / (df["monthly_salary"] + 1)
    else:
        df["debt_to_income"] = 0.0

    if "monthly_salary" in df.columns and "current_emi_amount" in df.columns:
        df["emi_pct_of_salary"] = np.where(
            df["monthly_salary"] > 0,
            df["current_emi_amount"] / df["monthly_salary"],
            0.0,
        )
    else:
        df["emi_pct_of_salary"] = 0.0

    if "emi_eligibility" not in df.columns:
        df["emi_eligibility"] = np.where((df["monthly_salary"] > 30000) & (df["debt_to_income"] < 0.35), "Eligible", "Not_Eligible")

    processed_file = PROCESSED_DIR / "emi_cleaned.csv"
    df.to_csv(processed_file, index=False)
    print("Saved processed file:", processed_file, " rows:", len(df))

    stratify_col = "emi_eligibility" if "emi_eligibility" in df.columns else None


    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df[stratify_col] if stratify_col else None)
    train, val = train_test_split(train, test_size=0.2, random_state=42, stratify=train[stratify_col] if stratify_col else None)

    out_train = SPLITS_DIR / "train.csv"
    out_val = SPLITS_DIR / "val.csv"
    out_test = SPLITS_DIR / "test.csv"

    train.to_csv(out_train, index=False)
    val.to_csv(out_val, index=False)
    test.to_csv(out_test, index=False)

    print("Saved splits ->", out_train, out_val, out_test)
    print("Train / Val / Test sizes:", len(train), len(val), len(test))


if __name__ == "__main__":
    run_pipeline()
