import streamlit as st
import pickle
import pandas as pd

# Load trained model
with open("fraud_model.pkl", "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Fraud Detection System", layout="centered")

st.title("💳 Fraud Detection System")
st.write("Predict whether a transaction is fraudulent using Machine Learning.")

MODEL_FEATURE_ORDER = [
    'step',
    'amount',
    'oldbalanceOrg',
    'newbalanceOrig',
    'oldbalanceDest',
    'newbalanceDest',
    'balance_diff_orig',
    'balance_diff_dest',
    'type_CASH_OUT',
    'type_DEBIT',
    'type_PAYMENT',
    'type_TRANSFER',
    'errorBalanceOrig',
    'errorBalanceDest'
]


# User inputs
step = st.number_input("Transaction Step", min_value=0)
amount = st.number_input("Transaction Amount", min_value=0.0)
oldbalanceOrg = st.number_input("Old Balance (Sender)", min_value=0.0)
newbalanceOrig = st.number_input("New Balance (Sender)", min_value=0.0)
oldbalanceDest = st.number_input("Old Balance (Receiver)", min_value=0.0)
newbalanceDest = st.number_input("New Balance (Receiver)", min_value=0.0)

transaction_type = st.selectbox(
    "Transaction Type",
    ["CASH_OUT", "TRANSFER", "PAYMENT", "DEBIT"]
)

# Encode transaction type (dummy variables)
type_cash_out = 1 if transaction_type == "CASH_OUT" else 0
type_debit = 1 if transaction_type == "DEBIT" else 0
type_payment = 1 if transaction_type == "PAYMENT" else 0
type_transfer = 1 if transaction_type == "TRANSFER" else 0

# Feature engineering (must match training)
balance_diff_orig = oldbalanceOrg - newbalanceOrig
balance_diff_dest = newbalanceDest - oldbalanceDest

errorBalanceOrig = oldbalanceOrg - newbalanceOrig - amount
errorBalanceDest = oldbalanceDest + amount - newbalanceDest

# Create input dataframe
input_dict = {
    'step': step,
    'amount': amount,
    'oldbalanceOrg': oldbalanceOrg,
    'newbalanceOrig': newbalanceOrig,
    'oldbalanceDest': oldbalanceDest,
    'newbalanceDest': newbalanceDest,
    'balance_diff_orig': balance_diff_orig,
    'balance_diff_dest': balance_diff_dest,
    'type_CASH_OUT': type_cash_out,
    'type_DEBIT': type_debit,
    'type_PAYMENT': type_payment,
    'type_TRANSFER': type_transfer,
    'errorBalanceOrig': errorBalanceOrig,
    'errorBalanceDest': errorBalanceDest
}

input_data = pd.DataFrame([input_dict])

# 🔒 Enforce exact training order
input_data = input_data[MODEL_FEATURE_ORDER]

# Prediction
if st.button("Predict Fraud"):
    probability = model.predict_proba(input_data)[0][1]
    threshold = 0.6  # business-defined risk threshold

    if probability >= threshold:
        st.error(f"⚠️ Fraudulent Transaction Detected (Probability: {probability:.2f})")
    else:
        st.success(f"✅ Legitimate Transaction (Fraud Probability: {probability:.2f})")


