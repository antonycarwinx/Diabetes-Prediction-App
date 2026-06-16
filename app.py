import streamlit as st
import joblib
import numpy as np
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("std_sca.pkl")
st.title("Diabetes Prediction App")
pregnancies = st.number_input("Pregnancies", min_value=0)
glucose = st.number_input("Glucose")
blood_pressure = st.number_input("Blood Pressure")
skin_thickness = st.number_input("Skin Thickness")
insulin = st.number_input("Insulin")
bmi = st.number_input("BMI")
dpf = st.number_input("Diabetes Pedigree Function")
age = st.number_input("Age")
if st.button("Predict"):
    data = np.array([[pregnancies,glucose,blood_pressure,skin_thickness,insulin,bmi,dpf,age]])
    data = scaler.transform(data)
    prediction = model.predict(data)
    if prediction[0] == 1:
        st.error("High Risk of Diabetes")
    else:
        st.success("Low Risk of Diabetes")