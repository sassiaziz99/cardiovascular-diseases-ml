import streamlit as st
import pandas as pd
import joblib

model = joblib.load('models/gradient_boosting_final.pkl')

st.title("Cardiovascular Disease Risk Predictor")
st.write("⚠️ This is an educational ML demo, not a medical diagnostic tool. Do not use for real medical decisions.")

age_years = st.number_input("Age (years)", min_value = 18, max_value=110, value=50)
height = st.number_input("Height (CM)", min_value=130, max_value=230, value=170)
weight = st.number_input("Weight (kg)", min_value=30, max_value=180, value=80)
ap_hi = st.number_input("Systolic BP", min_value=70, max_value=250, value=140)
ap_lo = st.number_input("Diastolic BP", min_value=40, max_value=150, value=80)
gender = st.selectbox("Gender (1: male, 2: female)", [1, 2])
cholesterol = st.selectbox("Cholesterol (1: normal, 2: above normal, 3: well above normal)", [1, 2, 3])
gluc = st.selectbox("Glucos (1: normal, 2: above normal, 3: well above normal)", [1, 2, 3])
smoke = st.selectbox("Smoke", [0, 1])
alco = st.selectbox("Alcohol", [0, 1])
active = st.selectbox("Physically Active", [0, 1])

if ap_lo > ap_hi:
    st.error("⚠️ Diastolic BP cannot be higher than Systolic BP. Please check your values.")
    
bmi = weight / ((height / 100) ** 2)
st.write(f"Calculated BMI: {bmi:.2f}")


if st.button("Predict"):
    if ap_lo > ap_hi:
        st.error("⚠️ Diastolic BP cannot be higher than Systolic BP. Please check your values.")
    else:
        input_data = pd.DataFrame([{
            'gender': gender,
            'height': height,
            'weight': weight,
            'ap_hi': ap_hi,
            'ap_lo': ap_lo,
            'cholesterol': cholesterol,
            'gluc': gluc,
            'smoke': smoke,
            'alco': alco,
            'active': active,
            'age_years': age_years,
            'bmi': bmi
        }])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Result")
        if prediction == 1:
            st.error(f"⚠️ Higher risk of cardiovascular disease (probability: {probability:.1%})")
        else:
            st.success(f"✅ Lower risk of cardiovascular disease (probability: {probability:.1%})")