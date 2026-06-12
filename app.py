import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Set professional wide-screen config
st.set_page_config(page_title="Temporal-Guard Automated v3", layout="wide")

# -------------------------------------------------------------
# PREMIUM UI: CUSTOM CSS FOR DARK SAAS DASHBOARD
# -------------------------------------------------------------
st.markdown("""
    <style>
    .stApp {
        background-color: #0E1117;
        color: #E0E6ED;
    }
    .stSelectbox label, .stTextArea label, p {
        color: #FFFFFF !important;
        font-weight: 600 !important;
        font-size: 15px !important;
    }
    .metric-card {
        background-color: #1F2937;
        padding: 24px;
        border-radius: 12px;
        border-left: 5px solid #3B82F6;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        margin-bottom: 15px;
    }
    .stMarkdown h3 {
        margin-top: 0px !important;
        padding-top: 0px !important;
        line-height: 1.2 !important;
    }
    div.stButton > button:first-child {
        background-color: #3B82F6;
        color: white;
        font-size: 16px;
        font-weight: bold;
        padding: 12px 24px;
        border-radius: 8px;
        border: none;
        transition: all 0.3s ease;
        width: 100%;
    }
    div.stButton > button:first-child:hover {
        background-color: #2563EB;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.4);
    }
    </style>
    """, unsafe_allow_html=True)

# 1. Load all 3 Pickled Engines safely
with open('xgb_guard_model.pkl', 'rb') as f:
    xgb_model = pickle.load(f)
with open('svm_guard_model.pkl', 'rb') as f:
    svm_model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    data_scaler = pickle.load(f)

# 2. UI Header
st.title("🛡️ Temporal-Guard v3.0 (Fully Automated)")
st.markdown("💻 **AI-Powered Framework: Automatically Extracts Telemetry Directly From User Text**")
st.markdown("---")

# 3. Side-by-Side Layout
col1, col2 = st.columns([1, 1.5], gap="large")

with col1:
    st.markdown("### 🎛️ Input Configuration")
    with st.container():
        
        # User input text box
        user_prompt = st.text_area("Enter your AI Video Generation Prompt:", 
                                   value="A cinematic shot of a warrior running fast through the rain with shifting camera angles.")
        
        # --- AUTOMATED NLP FEATURE EXTRACTION ENGINE ---
        words_list = user_prompt.lower().split()
        prompt_tokens = len(words_list)
        
        # High motion keywords detection
        motion_keywords = ['running', 'sprinting', 'fast', 'action', 'chase', 'flying', 'dancing', 'speed', 'motion']
        if any(word in words_list for word in motion_keywords):
            motion_index = 85  # Automatically extracted high motion
        else:
            motion_index = 25  # Automatically extracted calm motion
            
        # Chaotic environment keywords detection
        chaos_keywords = ['neon', 'thunderstorm', 'flashing', 'chaotic', 'lights', 'explosion', 'fire', 'cyberpunk']
        if any(word in words_list for word in chaos_keywords):
            face_variance = 1.9  # Automatically extracted high variance risk
        else:
            face_variance = 0.4  # Automatically extracted clean baseline
        # ------------------------------------------------
        
        # Display the auto-extracted parameters cleanly to the user
        st.markdown("#### 🤖 Auto-Extracted Telemetry Metrics:")
        st.write(f"• **Prompt Complexity:** {prompt_tokens} Tokens")
        st.write(f"• **Estimated Motion Intensity:** {motion_index}/100")
        st.write(f"• **Estimated Face Pixel Variance:** {face_variance}")
        
        st.markdown("---")
        selected_engine = st.selectbox("Select Core Prediction Engine:", 
                                       options=["Optimized SVM (96.45% F1)", "XGBoost Classifier (95.29% F1)"])
        
        st.markdown("<br>", unsafe_allow_html=True)
        submit_btn = st.button("Evaluate Frame Stability")

with col2:
    st.markdown("### 📊 Live Drift Analytics & Risk Matrix")
    
    if submit_btn:
        # Structure the auto-extracted features for predictions
        raw_data = pd.DataFrame({
            'prompt_token_count': [prompt_tokens],
            'motion_intensity_index': [motion_index],
            'face_variance_score': [face_variance]
        })
        
        # Engine Execution
        if "XGBoost" in selected_engine:
            prediction = int(xgb_model.predict(raw_data)[0])
        else:
            scaled_data = data_scaler.transform(raw_data)
            prediction = int(svm_model.predict(scaled_data)[0])
            
        # Display Outputs
        if prediction == 1:
            st.markdown("""
                <div class="metric-card" style="border-left: 5px solid #10B981;">
                    <span style='color: #9CA3AF; font-size: 14px; font-weight: bold;'>CHARACTER CONSISTENCY PREDICTION</span>
                    <h1 style='color: #10B981; margin: 0; font-size: 32px;'>✅ STABLE & CONSISTENT</h1>
                    <p style='color: #E0E6ED; font-size: 14px; margin-top: 10px;'>The character features, facial structure, and color mappings are forecasted to remain intact across frame layers.</p>
                </div>
            """, unsafe_allow_html=True)
            st.success("🎉 **Infrastructure Notice:** Safe to render. Low risk of temporal frame degradation.")
        else:
            st.markdown("""
                <div class="metric-card" style="border-left: 5px solid #EF4444;">
                    <span style='color: #9CA3AF; font-size: 14px; font-weight: bold;'>CHARACTER CONSISTENCY PREDICTION</span>
                    <h1 style='color: #EF4444; margin: 0; font-size: 32px;'>🚨 SEVERE DRIFT RISK DETECTED</h1>
                    <p style='color: #E0E6ED; font-size: 14px; margin-top: 10px;'>High motion or text complexity is highly likely to distort facial landmarks. Rerendering or prompt compression advised.</p>
                </div>
            """, unsafe_allow_html=True)
            st.error("⚠️ **Optimization Advice:** Try simplifying your prompt text or reducing high-speed action words to protect face consistency.")
    else:
        st.info("Click 'Evaluate Frame Stability' to trigger live inference models directly from your text prompt.")
