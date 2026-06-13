"""
Customer Churn Prediction — interactive web app.

Loads the trained pipeline and lets a user enter a customer's details to get a
churn probability and a plain-English risk band. This is the file that becomes
the public live demo when deployed (Streamlit Community Cloud / HF Spaces).

Run locally:  streamlit run app.py
"""

import json
import os
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "models/churn_model.joblib"
METRICS_PATH = "reports/metrics.json"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return None


model = load_model()
metrics = load_metrics()

st.title("📉 Customer Churn Predictor")
st.write(
    "Predicts the probability that a telecom customer will **churn** "
    "(cancel their service), trained on the IBM Telco Customer Churn dataset."
)

if metrics:
    best = metrics["best_model"]
    auc = metrics["comparison"][best]["roc_auc"]
    st.caption(f"Model in use: **{best}** · test ROC-AUC **{auc}**")

st.divider()
st.subheader("Customer details")

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", ["No", "Yes"])
    partner = st.selectbox("Has partner", ["No", "Yes"])
    dependents = st.selectbox("Has dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone = st.selectbox("Phone service", ["Yes", "No"])
    multilines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])

with col2:
    online_sec = st.selectbox("Online security", ["No", "Yes", "No internet service"])
    online_bk = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
    device = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
    tech = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
    tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])

payment = st.selectbox(
    "Payment method",
    ["Electronic check", "Mailed check",
     "Bank transfer (automatic)", "Credit card (automatic)"],
)
monthly = st.slider("Monthly charges ($)", 18.0, 119.0, 70.0)
total = st.slider("Total charges ($)", 0.0, 8685.0, float(round(monthly * tenure, 2)))

# Assemble a single-row frame with exactly the training columns
row = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": 1 if senior == "Yes" else 0,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multilines,
    "InternetService": internet,
    "OnlineSecurity": online_sec,
    "OnlineBackup": online_bk,
    "DeviceProtection": device,
    "TechSupport": tech,
    "StreamingTV": tv,
    "StreamingMovies": movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": total,
}])

if st.button("Predict churn risk", type="primary"):
    proba = float(model.predict_proba(row)[0, 1])
    pct = round(proba * 100, 1)

    if proba >= 0.66:
        band, color = "High risk", "🔴"
    elif proba >= 0.33:
        band, color = "Medium risk", "🟠"
    else:
        band, color = "Low risk", "🟢"

    st.metric("Churn probability", f"{pct}%", help="Probability this customer cancels.")
    st.subheader(f"{color} {band}")
    st.progress(proba)

    if proba >= 0.33:
        st.info(
            "Retention tip: month-to-month customers on electronic-check payments "
            "with short tenure are the highest-churn segment in this dataset — "
            "consider offering a contract upgrade or loyalty discount."
        )

st.divider()
st.caption(
    "Built with scikit-learn + Streamlit. Educational project; "
    "predictions reflect patterns in a public dataset, not real customers."
)
