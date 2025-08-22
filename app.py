import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("models/xgboost.pkl")

st.title("💳 Credit Card Fraud Detection System")
st.write("This app uses a trained XGBoost model to detect fraudulent transactions.")

# File uploader
uploaded_file = st.file_uploader("Upload a CSV file with transaction data", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.write("### Preview of Uploaded Data")
    st.dataframe(data.head())

    # Predict
    predictions = model.predict(data.drop("Class", axis=1, errors="ignore"))
    data["Prediction"] = predictions

    st.write("### Fraud Detection Results")

    # Highlight fraud rows
    def highlight_fraud(row):
        return ["background-color: red; color: white;" if row["Prediction"] == 1 else "" for _ in row]

    st.dataframe(data.style.apply(highlight_fraud, axis=1))

    # Fraud summary
    fraud_count = (data["Prediction"] == 1).sum()
    nonfraud_count = (data["Prediction"] == 0).sum()
    st.write(f"✅ Non-fraud transactions: {nonfraud_count}")
    st.write(f"🚨 Fraud transactions: {fraud_count}")
