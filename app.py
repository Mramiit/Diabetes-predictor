import streamlit as st
import torch
import numpy as np
import joblib
from model import DiabetesAnn

# Load scaler and model
scaler = joblib.load('scaler.pkl')

model = DiabetesAnn()
model.load_state_dict(torch.load('model.pth', map_location=torch.device('cpu')))
model.eval()

# Streamlit UI
st.title("Diabetes Prediction App")
st.markdown("Enter the patient details to predict the chance of diabetes.")

# Input fields
preg = st.number_input("Pregnancies", min_value=0)
glucose = st.number_input("Glucose", min_value=0)
bp = st.number_input("Blood Pressure", min_value=0)
skin = st.number_input("Skin Thickness", min_value=0)
insulin = st.number_input("Insulin", min_value=0)
bmi = st.number_input("BMI", min_value=0.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0)
age = st.number_input("Age", min_value=0)

# Prediction
if st.button("Predict"):
    # Preprocess input
    input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    input_scaled = scaler.transform(input_data)
    input_tensor = torch.FloatTensor(input_scaled)

    with torch.no_grad():
        output = model(input_tensor)
        prediction = "Diabetic" if output.item() > 0.5 else "Not Diabetic"
        st.success(f"Prediction: {prediction}")
