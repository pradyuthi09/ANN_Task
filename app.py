import streamlit as st
import pandas as pd
import numpy as np
import pickle

from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main {
    background-color:#0E1117;
}

.big-font {
    font-size:40px !important;
    font-weight:bold;
    color:#00E5FF;
    text-align:center;
}

.metric-card {
    padding:20px;
    border-radius:15px;
    background:#1E1E1E;
}
</style>
""", unsafe_allow_html=True)

# Load model
model = load_model("model.h5")

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("encoder.pkl", "rb") as f:
    encoders = pickle.load(f)

st.markdown(
    '<p class="big-font">📊 AI Customer Churn Prediction System</p>',
    unsafe_allow_html=True
)

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", [0,1])
    partner = st.selectbox("Partner", ["Yes","No"])
    dependents = st.selectbox("Dependents", ["Yes","No"])
    tenure = st.slider("Tenure", 0, 72, 12)

with col2:
    monthly = st.number_input("Monthly Charges", 0.0, 500.0, 50.0)
    total = st.number_input("Total Charges", 0.0, 10000.0, 1000.0)
    contract = st.selectbox(
        "Contract",
        ["Month-to-month","One year","Two year"]
    )
    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

if st.button("🔍 Predict Churn"):

    sample = {
        "gender":gender,
        "SeniorCitizen":senior,
        "Partner":partner,
        "Dependents":dependents,
        "tenure":tenure,
        "PhoneService":"Yes",
        "MultipleLines":"No",
        "InternetService":"Fiber optic",
        "OnlineSecurity":"No",
        "OnlineBackup":"No",
        "DeviceProtection":"No",
        "TechSupport":"No",
        "StreamingTV":"No",
        "StreamingMovies":"No",
        "Contract":contract,
        "PaperlessBilling":"Yes",
        "PaymentMethod":payment,
        "MonthlyCharges":monthly,
        "TotalCharges":total
    }

    df = pd.DataFrame([sample])

    for col in df.columns:
        if col in encoders:
            le = encoders[col]
            df[col] = le.transform(df[col])

    X = scaler.transform(df)

    prob = model.predict(X)[0][0]

    st.markdown("---")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Churn Probability",
            f"{prob*100:.2f}%"
        )

    with c2:
        if prob > 0.5:
            st.error("⚠️ Customer Likely To Leave")
        else:
            st.success("✅ Customer Will Stay")

    with c3:
        st.metric(
            "Retention Score",
            f"{(1-prob)*100:.2f}%"
        )

    st.progress(float(prob))

    chart_data = pd.DataFrame({
        "Metric":["Churn","Retention"],
        "Value":[prob*100,(1-prob)*100]
    })

    st.bar_chart(
        chart_data.set_index("Metric")
    )