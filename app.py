import streamlit as st
import pickle
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[0]
OUT_DIR = ROOT / "outputs"
CLF_PATH = OUT_DIR / "final_simple_clf.pkl"
REG_PATH = OUT_DIR / "final_simple_reg.pkl"

st.set_page_config(page_title="EMIPredict AI", layout="wide")

def build_input_df_for_model(age_val, salary_val, model):
    mapping = {"age": age_val, "monthly_salary": salary_val}
    if hasattr(model, "feature_names_in_"):
        cols = list(model.feature_names_in_)
        row = {c: mapping.get(c, 0) for c in cols}
        return pd.DataFrame([row])
    else:
        return pd.DataFrame([[age_val, salary_val]], columns=["age", "monthly_salary"])

st.title("EMIPredict AI — Financial Risk Assessment")
st.sidebar.title("Go to")
page = st.sidebar.radio("", ["EMI Eligibility", "Max EMI Calculator"])

if page == "EMI Eligibility":
    st.header("EMI Eligibility Prediction")
    st.write("Check whether you are eligible for EMI based on Age and Monthly Salary.")
    age = st.number_input("Enter Age", min_value=18, max_value=70, value=30)
    salary = st.number_input("Enter Monthly Salary (₹)", min_value=0, value=40000)
    clf = None
    try:
        with open(CLF_PATH, "rb") as f:
            clf = pickle.load(f)
    except Exception:
        clf = None

    if st.button("Predict Eligibility"):
        if clf is None:
            st.error("Eligibility model not found. Train models first.")
        else:
            X_clf = build_input_df_for_model(age, salary, clf)
            try:
                pred = clf.predict(X_clf)[0]
                if hasattr(clf, "predict_proba"):
                    conf = float(clf.predict_proba(X_clf).max())
                else:
                    conf = 0.0
                if int(pred) == 1:
                    st.success(f"Eligible for EMI (model prediction) (confidence {conf:.2f})")
                else:
                    st.error(f"Not eligible for EMI (model prediction) (confidence {conf:.2f})")
            except Exception as e:
                st.error(f"Classifier prediction failed: {e}")

if page == "Max EMI Calculator":
    st.header("Maximum Safe EMI Amount")
    st.write("Estimate maximum safe monthly EMI based on Age and Monthly Salary.")
    age = st.number_input("Enter Age", min_value=18, max_value=70, value=30, key="age2")
    salary = st.number_input("Enter Monthly Salary (₹)", min_value=0, value=40000, key="salary2")
    reg = None
    try:
        with open(REG_PATH, "rb") as f:
            reg = pickle.load(f)
    except Exception:
        reg = None

    if st.button("Predict Max EMI"):
        if reg is None:
            st.error("Regressor model not found. Train models first.")
        else:
            X_reg = build_input_df_for_model(age, salary, reg)
            try:
                max_emi = reg.predict(X_reg)[0]
                st.success(f"Estimated maximum safe EMI per month: ₹{round(float(max_emi),2)}")
            except Exception as e:
                st.error(f"Regressor prediction failed: {e}")

st.sidebar.markdown("This project builds a financial risk assessment platform using Machine Learning and Streamlit. It predicts:\n- EMI Eligibility (Classification)\n- Maximum EMI Amount (Regression)")
