from pathlib import Path
import pandas as pd

RAW = Path("data/raw/emi_prediction_dataset.csv")
PROCESSED = Path("data/processed/emi_cleaned.csv")


df = pd.read_csv(RAW)


df = df.drop_duplicates()
df = df.fillna(0)


df.to_csv(PROCESSED, index=False)
print(f"✅ Cleaned data saved to {PROCESSED}")
