import streamlit as st
import pandas as pd
import joblib

model = joblib.load("Logistic_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

st.title("Heart Disease Prediction")

age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Sex", ["M", "F"])
cp = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
restbps = st.number_input("Resting Blood Pressure", 80, 200, 120)
chol = st.number_input("Cholesterol", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120", [0, 1])
restecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
thalach = st.number_input("Max Heart Rate", 60, 220, 150)
exang = st.selectbox("Exercise Induced Angina", ["Y", "N"])
oldpeak = st.number_input("Oldpeak", 0.0, 6.0, 0.1)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

if st.button("Predict"):

    input_data = {
        "Age": age,
        "RestingBP": restbps,
        "Cholesterol": chol,
        "FastingBS": fbs,
        "MaxHR": thalach,
        "Oldpeak": oldpeak
    }

    input_data["Sex_" + sex] = 1
    input_data["ChestPainType_" + cp] = 1
    input_data["RestingECG_" + restecg] = 1
    input_data["ExerciseAngina_" + exang] = 1
    input_data["ST_Slope_" + st_slope] = 1

    input_df = pd.DataFrame([input_data])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    if prediction == 1:
        st.error("High risk of heart disease detected.")
    else:
        st.success("Low risk of heart disease detected.")
