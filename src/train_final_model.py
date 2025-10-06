import pandas as pd
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import math

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "processed" / "emi_cleaned.csv"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLF_PATH = OUT_DIR / "final_simple_clf.pkl"
REG_PATH = OUT_DIR / "final_simple_reg.pkl"

def safe_rmse(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return math.sqrt(mse)

def load_data(path):
    df = pd.read_csv(path)
    return df

def prepare_Xy_for_both(df):
    salary_cols = [c for c in df.columns if "monthly_salary" in c.lower()]
    salary_col = salary_cols[0] if salary_cols else None
    age_cols = [c for c in df.columns if "age" == c.lower() or c.lower().endswith("age")]
    age_col = age_cols[0] if age_cols else None

    if salary_col is None:
        raise ValueError("monthly_salary column not found")

    X = pd.DataFrame()
    X["age"] = pd.to_numeric(df[age_col], errors="coerce") if age_col else pd.NA
    X["monthly_salary"] = pd.to_numeric(df[salary_col], errors="coerce")
    if X["age"].isna().all():
        X["age"] = int(30)
    else:
        X["age"].fillna(int(X["age"].median(skipna=True)), inplace=True)
    X["monthly_salary"].fillna(0, inplace=True)

    y_clf_raw = df.get("emi_eligibility", df.get("emi eligibility", None))
    if y_clf_raw is None:
        raise ValueError("emi_eligibility target not found")
    if y_clf_raw.dtype == object:
        y_clf = y_clf_raw.str.lower().map(lambda v: 1 if "elig" in str(v).lower() else 0)
    else:
        y_clf = pd.to_numeric(y_clf_raw, errors="coerce").fillna(0).astype(int)

    y_reg_raw = df.get("max_monthly_emi", df.get("max monthly emi", df.get("max_monthly_emi ", None)))
    if y_reg_raw is None:
        # create reg target as emi_pct_of_salary * salary if not present or fallback to requested_amount
        if "emi_pct_of_salary" in df.columns:
            pct = pd.to_numeric(df["emi_pct_of_salary"], errors="coerce").fillna(0) / 100.0
            y_reg = (pd.to_numeric(df[salary_col], errors="coerce").fillna(0) * pct).astype(float)
        else:
            y_reg = pd.to_numeric(df.get("requested_amount", 0), errors="coerce").fillna(0)
    else:
        y_reg = pd.to_numeric(y_reg_raw, errors="coerce").fillna(0)

    return X, y_clf, y_reg

def main():
    df = load_data(RAW_PATH)
    print("Loading data...")
    print(f"Loaded rows: {len(df)}")
    X, y_clf, y_reg = prepare_Xy_for_both(df)

    Xc_train, Xc_test, yc_train, yc_test = train_test_split(X, y_clf, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(Xc_train, yc_train)
    preds_c = clf.predict(Xc_test)
    acc = (preds_c == yc_test).mean()
    print(f"Classifier accuracy: {acc:.3f}")

    Xr_train, Xr_test, yr_train, yr_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    reg = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    reg.fit(Xr_train, yr_train)
    preds_r = reg.predict(Xr_test)
    rmse = safe_rmse(yr_test, preds_r)
    r2 = r2_score(yr_test, preds_r)
    print(f"Regressor R2: {r2:.3f}, RMSE: {rmse:.2f}")

    with open(CLF_PATH, "wb") as f:
        pickle.dump(clf, f)
    with open(REG_PATH, "wb") as f:
        pickle.dump(reg, f)
    print("Saved classifier ->", CLF_PATH)
    print("Saved regressor ->", REG_PATH)
    print("Done.")

if __name__ == "__main__":
    main()
