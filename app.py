import streamlit as st
import joblib
import pandas as pd
from streamlit_lottie import st_lottie
import json
import time
import numpy as np

# --- 1. Load Model and Preprocessor (Reuse) ---
@st.cache_resource
def load_assets():
    """Loads the trained model, scaler, and Lottie animation."""
    try:
        model = joblib.load('knn_heart_model.pkl')
        scaler = joblib.load('scaler.pkl')
    except FileNotFoundError:
        st.error("Model files (knn_heart_model.pkl or scaler.pkl) not found. Please run 'train_and_save_model.py' first.")
        st.stop()
    
    # Simple Lottie animation data (Heartbeat) - for visual impact
    lottie_json = {
        "v": "5.5.2",
        "nm": "Heartbeat",
        "assets": [],
        "layers": [
            {
                "ty": 4, "nm": "Heart", "ind": 1, "refId": "comp_0",
                "ks": {"o": {"a": 0, "k": 100}, "r": {"a": 0, "k": 0}, "p": {"a": 0, "k": [960, 540, 0]}, "a": {"a": 0, "k": [960, 540, 0]}, "s": {"a": 1, "k": [{"t": 0, "s": [100, 100, 100]}, {"t": 10, "s": [110, 110, 100]}, {"t": 20, "s": [100, 100, 100]}]}},
                "shapes": [
                    {"ty": "gr", "nm": "Heart", "it": [
                        {"ty": "sh", "nm": "Path", "ks": {"a": 0, "k": {"i": [[0.573, 0.444], [-0.573, 0.444], [-0.573, -0.444], [0.573, -0.444]], "o": [[0.427, 0.556], [-0.427, 0.556], [-0.427, -0.556], [0.427, -0.556]], "v": [[-12, -18], [12, -18], [12, 6], [-12, 6]], "c": True}}, "mn": "ADBE Vector Shape"},
                        {"ty": "fl", "c": {"a": 0, "k": [1, 0.2, 0.2, 1]}, "o": {"a": 0, "k": 100}, "r": 1, "mn": "ADBE Vector Graphic - Fill"}
                    ], "hd": False}
                ]
            }
        ],
        "w": 1920, "h": 1080
    }
    return model, scaler, lottie_json

knn_model, feature_scaler, lottie_animation = load_assets()

# --- 2. Enhanced Custom CSS (Dark Mode Aesthetic) ---
def inject_custom_css():
    """Injects custom CSS for a modern, dark-mode, card-based look."""
    st.markdown("""
        <style>
        /* Import a clean Google Font */
        @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;600;800&display=swap');
        
        /* General Streamlit tweaks for Dark Mode */
        .stApp {
            background-color: #1E1E1E; /* Dark background */
            color: #E0E0E0; /* Light text */
            font-family: 'Montserrat', sans-serif;
        }

        /* Header Styling */
        h1 {
            color: #4CAF50; /* Primary green accent */
            text-align: center;
            font-weight: 800;
            padding-bottom: 10px;
        }
        h2, h3 {
            color: #E0E0E0;
            font-weight: 600;
        }
        
        /* Input Widget Styling (Dark, rounded, subtle focus animation) */
        .stSelectbox, .stNumberInput, .stSlider {
            background-color: #2D2D2D !important;
            border-radius: 8px;
            border: 1px solid #444444;
            padding: 5px;
            transition: border 0.3s ease;
        }
        /* Framer-like focus effect */
        .stSelectbox:focus, .stNumberInput:focus {
            border-color: #4CAF50 !important;
            box-shadow: 0 0 0 2px rgba(76, 175, 80, 0.5); 
        }

        /* Card container styling */
        .input-card, .prediction-card {
            background-color: #262626; /* Slightly lighter dark color */
            padding: 30px;
            border-radius: 12px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
            margin-top: 20px;
            border-left: 5px solid #4CAF50;
            transition: all 0.5s ease;
        }
        /* Hover effect (Framer-like subtle lift) */
        .input-card:hover {
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.6);
            transform: translateY(-2px);
        }

        /* Submit Button Styling */
        div.stButton > button:first-child {
            background-color: #4CAF50; /* Primary green */
            color: black;
            border: none;
            padding: 10px 20px;
            border-radius: 8px;
            font-size: 16px;
            font-weight: bold;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
            transition: all 0.3s ease;
            width: 100%;
        }

        div.stButton > button:first-child:hover {
            background-color: #66BB6A; /* Lighter green on hover */
            box-shadow: 0 6px 10px rgba(0, 0, 0, 0.5);
            transform: translateY(-1px); /* Subtle lift */
        }
        
        /* Prediction Text Styling */
        .prediction-text {
            font-size: 1.2em;
            font-weight: 600;
            color: #BBBBBB;
        }
        
        /* Custom progress bar look */
        .stProgress > div > div > div > div {
            background-color: #4CAF50;
        }

        /* Framer-like entrance animation for prediction result */
        @keyframes slideIn {
            from { opacity: 0; transform: translateY(50px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .prediction-card {
            animation: slideIn 0.8s ease-out;
        }
        
        </style>
        """, unsafe_allow_html=True)

# Inject the custom CSS
inject_custom_css()

# --- 3. UI Layout ---
st.set_page_config(
    page_title="Cardio-Vascular Predictor",
    layout="wide",
    initial_sidebar_state="collapsed",
    # Set Streamlit's internal theme vars for dark mode consistency
    menu_items={'About': "An ML model deployment demo using Streamlit and custom CSS."}
)

# Title and Subheader
st.title("❤️‍🩹 Cardiovascular Risk Assessment")
st.subheader("KNN Model Deployment Demo")

# Lottie Animation and Info Sidebar (using columns for better main page flow)
col_lottie, col_info = st.columns([1, 2])

with col_lottie:
    # Lottie Animation for motion graphics
    st_lottie(
        lottie_animation,
        height=180,
        key="heart_animation",
    )

with col_info:
    st.markdown("""
    ### Project Overview 📊
    This production-grade demo utilizes a **K-Nearest Neighbors (KNN)** model trained on clinical patient data 
    to assess the risk of heart disease. The model and its preprocessing scaler are serialized 
    and loaded for instant, real-time prediction.
    """)

st.markdown('<div class="input-card">', unsafe_allow_html=True)
st.markdown("### 📋 Patient Clinical Data Input")

# --- Form for 13 Inputs ---
with st.form(key='heart_predictor_form'):
    
    # Row 1: Age, Sex, CP
    st.markdown("#### Patient Demographics")
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age (years) 🧑", min_value=1, max_value=120, value=50)
    with col2:
        sex = st.selectbox("Sex 🚻", options=['Male', 'Female'], index=0)
        sex_val = 1 if sex == 'Male' else 0
    with col3:
        cp = st.selectbox("Chest Pain Type (cp) 🤕", options=[0, 1, 2, 3], index=1, help="0=Typical Angina, 1=Atypical Angina, 2=Non-Anginal Pain, 3=Asymptomatic")

    # Row 2 & 3: Physiological Metrics
    st.markdown("#### Key Physiological Metrics")
    col4, col5, col6 = st.columns(3)
    with col4:
        trestbps = st.number_input("Resting BP (mm Hg) 🩸", min_value=80, max_value=200, value=120, help="Resting blood pressure (on admission)")
    with col5:
        chol = st.number_input("Serum Cholestoral (mg/dl) 🍕", min_value=100, max_value=600, value=250)
    with col6:
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs) 🍬", options=[0, 1], index=0, help="1 = true; 0 = false")
        
    col7, col8, col9 = st.columns(3)
    with col7:
        restecg = st.selectbox("Resting ECG (restecg) 📉", options=[0, 1, 2], index=1, help="0=Normal, 1=ST-T wave abnormality, 2=Hypertrophy")
    with col8:
        thalach = st.number_input("Max Heart Rate (thalach) 🏃", min_value=60, max_value=220, value=150)
    with col9:
        exang = st.selectbox("Exercise Induced Angina (exang) 🏋️", options=[0, 1], index=0, help="1 = yes; 0 = no")

    # Row 4: Advanced Metrics
    st.markdown("#### Advanced Clinical Findings")
    col10, col11, col12, col13 = st.columns(4)
    with col10:
        oldpeak = st.slider("ST depression (oldpeak)", min_value=0.0, max_value=6.2, value=1.0, step=0.1, help="ST depression induced by exercise relative to rest")
    with col11:
        slope = st.selectbox("Slope of ST Segment (slope)", options=[0, 1, 2], index=1, help="0=Upsloping, 1=Flat, 2=Downsloping")
    with col12:
        ca = st.selectbox("Vessels Colored by Flouroscopy (ca)", options=[0, 1, 2, 3, 4], index=0, help="Number of major vessels (0-4)")
    with col13:
        thal = st.selectbox("Thal Status (thal)", options=[0, 1, 2, 3], index=2, help="1: fixed defect, 2: normal, 3: reversible defect")
    
    # Submission Button
    st.markdown("---")
    submitted = st.form_submit_button("🩺 Predict Heart Disease Risk")

st.markdown('</div>', unsafe_allow_html=True)

# --- 4. Prediction Logic ---
if submitted:
    # 1. Prepare Input Data
    input_data = pd.DataFrame([[age, sex_val, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]],
                              columns=['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'])

    # 2. Scale Input Data
    with st.spinner('Scaling data and running KNN analysis...'):
        time.sleep(1) # Simulated delay for better UX
        scaled_input = feature_scaler.transform(input_data)

    # 3. Predict Probability and Class
    prediction_proba = knn_model.predict_proba(scaled_input)[0]
    prediction_class = knn_model.predict(scaled_input)[0]
    
    # 4. Determine Result Display
    prob_disease = prediction_proba[1] * 100

    # Output Card with Framer-like Entrance Animation
    st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
    
    if prediction_class == 1:
        st.markdown(f"<h2 style='color:#FF4B4B;'>High Risk Detected 🚨</h2>", unsafe_allow_html=True)
        st.markdown(f"<p class='prediction-text'>Predicted Likelihood of **Heart Disease:**</p>", unsafe_allow_html=True)
        st.metric(label="Risk Probability", value=f"{prob_disease:.1f}%", delta="High Concern")
        st.progress(prob_disease / 100)
        st.warning("The model suggests a strong likelihood of heart disease. **Immediate consultation** with a medical professional is strongly advised.", icon="⚠️")
    else:
        st.markdown(f"<h2 style='color:#4CAF50;'>Low Risk Detected ✅</h2>", unsafe_allow_html=True)
        st.markdown(f"<p class='prediction-text'>Predicted Likelihood of **No Heart Disease:**</p>", unsafe_allow_html=True)
        st.metric(label="Risk Probability", value=f"{prob_disease:.1f}%", delta="Low Concern", delta_color="inverse")
        st.progress(prob_disease / 100)
        st.info("The model suggests a low likelihood of heart disease. Maintain **regular check-ups** and a healthy lifestyle.", icon="👍")
    
    st.markdown('</div>', unsafe_allow_html=True)