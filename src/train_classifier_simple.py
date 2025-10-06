import pandas as pd
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "processed" / "emi_cleaned.csv"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "final_simple_clf.pkl"

def load_data(path):
    df = pd.read_csv(path)
    return df

def prepare_Xy(df):
    salary_cols = [c for c in df.columns if "monthly_salary" in c.lower()]
    salary_col = salary_cols[0] if salary_cols else None
    age_cols = [c for c in df.columns if "age" == c.lower() or c.lower().endswith("age")]
    age_col = age_cols[0] if age_cols else None

    if age_col is None:
        df["age"] = df.get("age", pd.Series([pd.NA]*len(df)))
    if salary_col is None:
        raise ValueError("monthly_salary column not found in dataset")

    X = pd.DataFrame()
    X["age"] = pd.to_numeric(df[age_col], errors="coerce") if age_col else pd.to_numeric(df["age"], errors="coerce")
    X["monthly_salary"] = pd.to_numeric(df[salary_col], errors="coerce")
    X["age"].fillna(int(X["age"].median(skipna=True) if not X["age"].isna().all() else 30), inplace=True)
    X["monthly_salary"].fillna(0, inplace=True)

    y_raw = df.get("emi_eligibility", df.get("emi eligibility", df.get("emi_eligibility ", None)))
    if y_raw is None:
        raise ValueError("emi_eligibility target not found")

    if y_raw.dtype == object:
        y = y_raw.str.lower().map(lambda v: 1 if "elig" in str(v).lower() else 0)
    else:
        y = pd.to_numeric(y_raw, errors="coerce").fillna(0).astype(int)
    return X, y

def main():
    df = load_data(RAW_PATH)
    X, y = prepare_Xy(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Classifier accuracy: {acc:.3f}")
    with open(OUT_PATH, "wb") as f:
        pickle.dump(clf, f)
    print(f"Saved classifier -> {OUT_PATH}")

if __name__ == "__main__":
    main()
