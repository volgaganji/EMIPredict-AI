# src/data.py
from pathlib import Path
import pandas as pd

def load_data(path: str = "data/raw/emi_prediction_dataset.csv") -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found at {p.resolve()}")
    return pd.read_csv(p)
