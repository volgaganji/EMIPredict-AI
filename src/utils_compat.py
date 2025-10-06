import pandas as pd
import numpy as np

def find_column(df, candidates):
    cols = [c for c in df.columns]
    for name in candidates:
        if name in cols:
            return name
    lower_map = {c.lower(): c for c in cols}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return None

def ensure_numeric_series(s, fill_with=None):
    if s is None:
        return None
    se = pd.to_numeric(s, errors="coerce")
    if se.isna().all():
        if fill_with is None:
            return se.fillna(0)
        return se.fillna(fill_with)
    if fill_with is not None:
        return se.fillna(fill_with)
    return se.fillna(se.median())

def ensure_age_column(df):
    age_cands = ["age","age_years","age_year","age_years_of_customer","customer_age","years_of_age"]
    col = find_column(df, age_cands)
    if col is None:
        med = None
        for c in df.columns:
            try:
                tmp = pd.to_numeric(df[c], errors="coerce")
                if tmp.notna().any():
                    med = tmp.median()
                    break
            except Exception:
                continue
        med = 30 if med is None or np.isnan(med) else int(med)
        df["age"] = med
        return "age"
    df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[col].isna().all():
        df[col] = int(df[col].median() if not df[col].median() is None else 30)
    df[col] = df[col].fillna(int(df[col].median() if not np.isnan(df[col].median()) else 30)).astype(int)
    if col != "age":
        df.rename(columns={col: "age"}, inplace=True)
        return "age"
    return col

def ensure_salary_column(df):
    sal_cands = ["monthly_salary","salary","monthly_income","monthly_pay","income","monthly_net_salary"]
    col = find_column(df, sal_cands)
    if col is None:
        df["monthly_salary"] = 0
        return "monthly_salary"
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    if col != "monthly_salary":
        df.rename(columns={col: "monthly_salary"}, inplace=True)
        return "monthly_salary"
    return col

def normalize_target_eligibility(series):
    if series is None:
        return None
    s = series.astype(str).str.strip().str.lower()
    mapping = {}
    vals = s.unique()
    if set(vals).issubset({"0","1","0.0","1.0"}):
        return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)
    if any(v in ["eligible","yes","y","1","true","t"] for v in vals):
        def map_fn(x):
            if x in ["eligible","yes","y","true","t","1","1.0"]:
                return 1
            try:
                return int(float(x))
            except:
                return 0
        return s.map(map_fn).fillna(0).astype(int)
    try:
        return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)
    except:
        return s.map(lambda x: 1 if str(x).lower() in ("eligible","yes","y","true","t") else 0).astype(int)
