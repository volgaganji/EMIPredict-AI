import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

RAW_PATH = Path("data/processed/emi_cleaned.csv")


def main():
    df = pd.read_csv(RAW_PATH)
    age = next((c for c in df.columns if "age" in c.lower()), None)
    salary = next((c for c in df.columns if "salary" in c.lower()), None)
    if age is None or salary is None:
        raise KeyError("age and monthly salary columns required for model comparison.")
    X = df[[age, salary]].copy()
    X.columns = ["age", "monthly_salary"]
    X["age"] = pd.to_numeric(X["age"], errors="coerce").fillna(30)
    X["monthly_salary"] = pd.to_numeric(X["monthly_salary"], errors="coerce").fillna(0)
    y = pd.to_numeric(df["emi_eligibility"].replace({"Eligible": 1, "Not_Eligible": 0}), errors="coerce").dropna().astype(int)
    mask = ~pd.isna(df["emi_eligibility"])
    X = X[mask]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = LogisticRegression(max_iter=500)
    clf.fit(X_train, y_train)
    print("LogReg acc:", accuracy_score(y_test, clf.predict(X_test)))


if __name__ == "__main__":
    main()
