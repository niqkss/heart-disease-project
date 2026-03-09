import streamlit as st
import pandas as pd
import numpy as np
import io
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

# --- 1. SETTINGS & STYLING ---
st.set_page_config(page_title="HeartCare AI", page_icon="💓", layout="wide")

# --- Dynamic CSS for Light/Dark Mode ---
st.markdown("""
    <style>
    /* Metric boxes with subtle border instead of solid background */
    .stMetric { 
        padding: 15px; 
        border-radius: 10px; 
        border: 1px solid rgba(128, 128, 128, 0.2);
    }
    
    /* Form styling that respects the current theme */
    [data-testid="stForm"] { 
        border: 1px solid rgba(128, 128, 128, 0.3); 
        padding: 25px; 
        border-radius: 15px; 
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. DATA & MODEL (CACHED) ---
@st.cache_resource
def load_and_train():
    # Load dataset
    df = pd.read_csv('processed.cleveland.data', header=None)
    df.replace('?', pd.NA, inplace=True)
    df.dropna(inplace=True)
    df = df.astype(float)
    
    # Target: 0 = No Disease, 1 = Disease
    df[13] = df[13].apply(lambda x: 0 if x == 0 else 1)
    
    feature_names = ['Age', 'Sex', 'Chest Pain', 'Resting BP', 'Cholesterol', 'FBS', 
                     'Rest ECG', 'Max HR', 'Ex Angina', 'Oldpeak', 'Slope', 'CA', 'Thal']
    
    X = df.iloc[:, :-1]
    X.columns = feature_names
    y = df.iloc[:, -1]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    return model, scaler, acc, cm, feature_names

model, scaler, accuracy, conf_matrix, feature_names = load_and_train()

# --- 3. DASHBOARD UI ---
st.title("🩺 HeartCare AI Diagnostic Portal")
st.write("Professional-grade cardiac risk assessment tool.")

tab1, tab2 = st.tabs(["📋 Patient Assessment", "📊 System Metrics"])

with tab1:
    with st.form("clinical_form"):
        st.subheader("I. Patient Demographics")
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", 1, 120, 50)
        sex = c2.selectbox("Sex", [0, 1], format_func=lambda x: "Male" if x == 1 else "Female")
        thal = c3.selectbox("Thalassemia", [3, 6, 7], format_func=lambda x: {3:"Normal", 6:"Fixed", 7:"Reversible"}[x])

        st.subheader("II. Vital Signs")
        c4, c5, c6 = st.columns(3)
        trestbps = c4.number_input("Resting BP (mm Hg)", 50, 250, 120)
        chol = c5.number_input("Serum Cholesterol (mg/dl)", 100, 600, 200)
        thalach = c6.number_input("Max Heart Rate", 60, 220, 150)

        st.subheader("III. Clinical Tests")
        c7, c8, c9 = st.columns(3)
        cp = c7.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
        exang = c8.selectbox("Exercise Angina", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        ca = c9.selectbox("Major Vessels Colored", [0, 1, 2, 3])

        with st.expander("🔬 Advanced EKG / ST Markers"):
            c10, c11, c12, c13 = st.columns(4)
            fbs = c10.selectbox("FBS > 120 mg/dl", [0, 1], format_func=lambda x: "True" if x == 1 else "False")
            restecg = c11.selectbox("Resting ECG Result", [0, 1, 2])
            oldpeak = c12.number_input("ST Depression", 0.0, 10.0, 1.0)
            slope = c13.selectbox("Peak ST Slope", [0, 1, 2])

        submit_btn = st.form_submit_button("Generate AI Assessment")

    if submit_btn:
        # Prep patient data
        p_input = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
        p_scaled = scaler.transform(p_input)
        
        prediction = model.predict(p_scaled)[0]
        prob = model.predict_proba(p_scaled)[0][1]
        risk_status = "HIGH" if prediction == 1 else "LOW"
        
        st.divider()
        res_col1, res_col2 = st.columns([1, 2])
        
        with res_col1:
            st.subheader("Analysis Results")
            if prediction == 1:
                st.error(f"**{risk_status} RISK DETECTED**")
            else:
                st.success(f"**{risk_status} RISK DETECTED**")
            st.metric("Probability Factor", f"{prob*100:.1f}%")

        with res_col2:
            st.subheader("Clinical Summary")
            st.write(f"Patient ({age}y, {'M' if sex == 1 else 'F'}) shows a **{risk_status.lower()}** likelihood of cardiac disease based on 13 variables.")
            
            # --- PDF GENERATOR ---
            def create_pdf_report():
                buffer = io.BytesIO()
                p = canvas.Canvas(buffer, pagesize=letter)
                p.setFont("Helvetica-Bold", 18)
                p.drawString(100, 750, "HeartCare AI Diagnostics: Clinical Report")
                p.setFont("Helvetica", 12)
                p.line(100, 735, 500, 735)
                p.drawString(100, 700, f"Patient Profile: {age} year old {'Male' if sex == 1 else 'Female'}")
                p.drawString(100, 680, f"Vital Signs: BP {trestbps} mm Hg | Chol {chol} mg/dl")
                p.setFont("Helvetica-Bold", 14)
                p.drawString(100, 640, f"Assessment: {risk_status} RISK")
                p.drawString(100, 620, f"AI Probability Score: {prob*100:.1f}%")
                p.setFont("Helvetica-Oblique", 10)
                p.drawString(100, 580, "Note: This is an AI screening tool and not a replacement for clinical diagnosis.")
                p.save()
                buffer.seek(0)
                return buffer

            st.download_button(
                label="📥 Download Clinical PDF Report",
                data=create_pdf_report(),
                file_name=f"Heart_Report_{age}_{risk_status}.pdf",
                mime="application/pdf"
            )

with tab2:
    st.header("Model Performance & Logic")
    t1, t2 = st.columns(2)
    
    with t1:
        st.metric("Algorithm Training Accuracy", f"{accuracy*100:.2f}%")
        st.write("**Key Drivers (Feature Importance)**")
        # Feature Importance logic
        importances = model.feature_importances_
        sorted_idx = np.argsort(importances)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.barh([feature_names[i] for i in sorted_idx], importances[sorted_idx], color='#ff4b4b')
        st.pyplot(fig)

    with t2:
        st.write("**Confusion Matrix**")
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', ax=ax_cm)
        st.pyplot(fig_cm)
