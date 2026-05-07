import streamlit as st
import pandas as pd
import joblib

model = joblib.load("job_role_model.pkl")
encoder = joblib.load("job_role_encoder.pkl")

st.title("Job Role Prediction System")

skills = st.text_input("Skills")
education = st.selectbox("Education", ["BTech", "MBA", "BSc", "Unknown"])
experience = st.slider("Experience (Years)", 0, 15, 3)
industry = st.selectbox("Preferred Industry", ["IT", "Finance", "HR", "Marketing", "Unknown"])
level = st.selectbox("Programming Level", ["Basic", "Intermediate", "Advanced"])

if st.button("Predict Job Role"):
    df = pd.DataFrame([{
        'Skills': skills,
        'Education': education,
    
        'Experience_Years': experience,
        'Preferred_Industry': industry,
        'Programming_Level': level
    }])

    pred = model.predict(df)
    role = encoder.inverse_transform(pred)[0]
    st.success(f"Recommended Job Role: {role}")
