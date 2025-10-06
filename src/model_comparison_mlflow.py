import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error
import mlflow
import mlflow.sklearn
import math

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "processed" / "emi_cleaned.csv"

def safe_rmse(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))

def load_and_prep():
    df = pd.read_csv(RAW_PATH)
    salary_cols = [c for c in df.columns if "monthly_salary" in c.lower()]
    salary_col = salary_cols[0] if salary_cols else None
    age_cols = [c for c in df.columns if "age" == c.lower() or c.lower().endswith("age")]
    age_col = age_cols[0] if age_cols else None
    if salary_col is None:
        raise ValueError("monthly_salary column not found")

    X = pd.DataFrame()
    X["age"] = pd.to_numeric(df[age_col], errors="coerce") if age_col else pd.NA
    X["monthly_salary"] = pd.to_numeric(df[salary_col], errors="coerce")
    X["age"].fillna(int(X["age"].median(skipna=True) if not X["age"].isna().all() else 30), inplace=True)
    X["monthly_salary"].fillna(0, inplace=True)

    y_clf_raw = df.get("emi_eligibility")
    if y_clf_raw is None:
        raise ValueError("emi_eligibility not found")
    if y_clf_raw.dtype == object:
        y_clf = y_clf_raw.str.lower().map(lambda v: 1 if "elig" in str(v).lower() else 0)
    else:
        y_clf = pd.to_numeric(y_clf_raw, errors="coerce").fillna(0).astype(int)

    y_reg_raw = df.get("max_monthly_emi")
    if y_reg_raw is None:
        if "emi_pct_of_salary" in df.columns:
            pct = pd.to_numeric(df["emi_pct_of_salary"], errors="coerce").fillna(0) / 100.0
            y_reg = (pd.to_numeric(df[salary_col], errors="coerce").fillna(0) * pct).astype(float)
        else:
            y_reg = pd.to_numeric(df.get("requested_amount", 0), errors="coerce").fillna(0)
    else:
        y_reg = pd.to_numeric(y_reg_raw, errors="coerce").fillna(0)
    return X, y_clf, y_reg

def run_models():
    X, y_clf, y_reg = load_and_prep()
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(X, y_clf, test_size=0.2, random_state=42)
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)

    classifiers = {
        "Logistic": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=100),
        "GradientBoost": GradientBoostingClassifier()
    }
    regressors = {
        "Linear": LinearRegression(),
        "RandomForestR": RandomForestRegressor(n_estimators=100),
        "GradientBoostR": GradientBoostingRegressor()
    }

    mlflow.set_experiment("emi_model_comparison")
    for name, clf in classifiers.items():
        with mlflow.start_run(run_name=f"classifier_{name}"):
            clf.fit(Xc_train, yc_train)
            preds = clf.predict(Xc_test)
            acc = accuracy_score(yc_test, preds)
            mlflow.log_metric("accuracy", float(acc))
            mlflow.sklearn.log_model(clf, f"classifier_{name}")
            print(f"classifier {name} -> accuracy {acc:.3f}")

    for name, reg in regressors.items():
        with mlflow.start_run(run_name=f"regressor_{name}"):
            reg.fit(Xr_train, yr_train)
            preds = reg.predict(Xr_test)
            rmse = safe_rmse(yr_test, preds)
            r2 = r2_score(yr_test, preds)
            mlflow.log_metric("rmse", float(rmse))
            mlflow.log_metric("r2", float(r2))
            mlflow.sklearn.log_model(reg, f"regressor_{name}")
            print(f"regressor {name} -> RMSE {rmse:.2f}, R2 {r2:.3f}")

if __name__ == "__main__":
    run_models()
