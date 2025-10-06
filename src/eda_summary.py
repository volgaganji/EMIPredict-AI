import pandas as pd

df = pd.read_csv("data/processed/emi_cleaned.csv")

summary = {
    "shape": df.shape,
    "missing_values": df.isnull().sum().to_dict(),
    "numeric_summary": df.describe().to_dict()
}

pd.DataFrame(summary["numeric_summary"]).to_csv("outputs/eda_summary.csv")
print("✅ EDA summary saved to outputs/eda_summary.csv")
