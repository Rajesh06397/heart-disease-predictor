import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/predict"

st.title("Heart Disease Risk Predictor")

# Inputs
age = st.number_input("Age", min_value=1, max_value=120, value=50)
sex = st.selectbox("Sex (1=Male, 0=Female)", [1, 0])
chest_pain = st.selectbox("Chest Pain", ["typical", "nontypical", "nonanginal", "asymptomatic"])
restbp = st.number_input("RestBP", value=120)
chol = st.number_input("Chol", value=200)
fbs = st.selectbox("Fbs (1=True, 0=False)", [0, 1])
restecg = st.selectbox("RestECG", [0, 1, 2])
maxhr = st.number_input("MaxHR", value=150)
exang = st.selectbox("ExAng (1=Yes, 0=No)", [0, 1])
oldpeak = st.number_input("Oldpeak", value=1.0)
slope = st.selectbox("Slope", [1, 2, 3])
ca = st.number_input("Ca", value=0.0)
thal = st.selectbox("Thal", ["normal", "fixed", "reversable"])

if st.button("Predict"):
    payload = {
        "Age": age,
        "Sex": sex,
        "ChestPain": chest_pain,
        "RestBP": restbp,
        "Chol": chol,
        "Fbs": fbs,
        "RestECG": restecg,
        "MaxHR": maxhr,
        "ExAng": exang,
        "Oldpeak": oldpeak,
        "Slope": slope,
        "Ca": ca,
        "Thal": thal
    }

    r = requests.post(API_URL, json=payload)
    if r.status_code == 200:
        result = r.json()
        pred = result["prediction"]
        p0, p1 = result["probabilities"]

        st.subheader("Result")
        st.write("Prediction:", "Risk (Yes)" if pred == 1 else "No Risk")
        st.write(f"Probability Risk (Yes): {p1:.2f}")
        st.write(f"Probability No Risk: {p0:.2f}")
    else:
        st.error(f"API Error: {r.text}")
        st.subheader("Result")
        risk_prob = p1
        no_risk_prob = p0

        if pred == 1:
            st.error("High Risk (Model predicts heart disease risk)")
        else:
            st.success("Low Risk (Model predicts no heart disease risk)")

        st.progress(float(risk_prob))
        st.write(f"Risk probability: {risk_prob:.2f}")
        st.write(f"No-risk probability: {no_risk_prob:.2f}")
