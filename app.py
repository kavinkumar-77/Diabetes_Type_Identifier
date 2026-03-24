import streamlit as st
import joblib
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Diabetes Type Identifier", layout="wide", page_icon="🩺")

# Load models safely
@st.cache_resource
def load_bert():
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_resource
def load_ml_model():
    try:
        return joblib.load('models/diabetes_rf_bert.joblib')
    except Exception:
        return None

# Custom CSS for aesthetics
st.markdown("""
<style>
    .reportview-container { background: #f0f4f8; }
    .stButton>button { width: 100%; border-radius: 8px; font-weight: bold; background-color: #007bff; color: white; }
    .stButton>button:hover { background-color: #0056b3; }
</style>
""", unsafe_allow_html=True)

st.title("🩺 Advanced Diabetes Type Identifier")
st.markdown("""
Welcome to the Diabetes Prediction System inspired by modern clinical practices.
This application leverages **Random Forest** and **BERT NLP** models to analyze both structured vitals and unstructured clinical notes.
""")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Patient Vitals (EHR)")
    age = st.slider("Age", 5, 100, 45)
    bmi = st.slider("BMI", 15.0, 60.0, 28.0)
    glucose = st.slider("Fasting Glucose (mg/dL)", 50, 400, 100)
    hba1c = st.slider("HbA1c (%)", 4.0, 15.0, 5.5)
    sys_bp = st.slider("Systolic BP", 80, 200, 120)
    dia_bp = st.slider("Diastolic BP", 50, 120, 80)

with col2:
    st.subheader("Clinical NLP Context")
    note = st.text_area("Physician Notes:", height=180,
                        value="Patient presents for routine checkup. Vitals normal, complains of slight fatigue. No extreme thirst reported.")
    
    classify_btn = st.button("Predict Diabetes Diagnosis", use_container_width=True)

    if classify_btn:
        bert = load_bert()
        model = load_ml_model()
        
        if model is None:
            st.error("Model unavailable. Train by running `python src/train.py`.")
        else:
            with st.spinner("Extracting dynamic BERT embeddings from clinical notes..."):
                emb = bert.encode([note])
                
            emb_df = pd.DataFrame(emb, columns=[f'bert_emb_{i}' for i in range(emb.shape[1])])
            
            struct_data = {
                'Age': [age], 'BMI': [bmi], 'Fasting_Glucose': [glucose],
                'HbA1c': [hba1c], 'Systolic_BP': [sys_bp], 'Diastolic_BP': [dia_bp]
            }
            struct_df = pd.DataFrame(struct_data)
            
            # Form final feature vector
            X_input = pd.concat([struct_df, emb_df], axis=1)
            
            # Predict
            pred = model.predict(X_input)[0]
            probs = model.predict_proba(X_input)[0]
            
            classes = {0: 'None', 1: 'Type 2 Diabetes', 2: 'Type 1 Diabetes', 3: 'Gestational Diabetes'}
            # UI display map
            colors = {0: 'green', 1: 'red', 2: 'orange', 3: 'purple'}
            
            st.markdown("---")
            st.markdown(f"### Diagnosis: <span style='color:{colors[pred]}'>{classes[pred]}</span>", unsafe_allow_html=True)
            
            st.markdown("**Model Confidence Thresholds:**")
            
            # Progress bars for probabilities
            for i, class_name in classes.items():
                st.write(f"{class_name} ({probs[i]:.1%})")
                st.progress(float(probs[i]))
