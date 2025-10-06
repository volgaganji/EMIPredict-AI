# EMIPredict AI – Intelligent Financial Risk Assessment Platform

## Overview
EMIPredict AI is an end-to-end financial risk assessment and EMI prediction platform.  
It predicts:
- **EMI Eligibility (Classification)**
- **Maximum EMI Amount (Regression)**

The system combines data preprocessing, feature engineering, multiple machine learning models, and an interactive Streamlit web app for real-time EMI predictions.


## 🧠 Features
✅ EMI Eligibility Classification using Logistic Regression, Random Forest, and XGBoost  
✅ Maximum EMI Amount Prediction using Linear Regression, Random Forest Regressor, and XGBoost Regressor  
✅ MLflow experiment tracking and model registry integration  
✅ Clean, real-time Streamlit interface for user inputs and predictions  
✅ Data preprocessing pipeline with scaling, encoding, and feature selection  
✅ Processed dataset with 22 input variables and 2 target outputs  

---

## 📂 Project Structure
EMIPredicts/
│
├── app.py 
├── requirements.txt 
├── README.md 
│
├── data/
│ ├── raw/ 
│ ├── processed/ 
│ └── splits/
│
├── src/
│ ├── data_prep.py 
│ ├── features_and_splits.py 
│ ├── train_models.py 
│ ├── model_comparison_mlflow.py 
│ └── predict.py 
│
├── outputs/
│ ├── final_simple_clf.pkl 
│ ├── final_simple_reg.pkl 
│ └── predictions.csv 
│
└── .venv/ 


---

## 🚀 How It Works
1. **Data Preparation:**  
   The dataset of 400,000 records is cleaned and transformed to create high-quality financial features.

2. **Model Training:**  
   - Classification models predict EMI eligibility.  
   - Regression models predict maximum EMI amount.  
   - MLflow tracks and compares model performance.

3. **Streamlit Web App:**  
   Users enter their financial details (e.g., salary, age, expenses).  
   The app instantly predicts:
   - EMI eligibility (Eligible / Not Eligible / High Risk)
   - Maximum EMI amount (numerical output)

---

## 📊 Evaluation Metrics
- Classification Accuracy > 90%  
- Regression RMSE < 2000 INR  
- MLflow integration for experiment tracking  
- Model versioning for production readiness  

---

## 🧩 Business Impact
- Reduces manual risk assessment time by 80%  
- Enables real-time loan approvals for financial institutions  
- Provides a transparent and data-driven decision-making framework  

