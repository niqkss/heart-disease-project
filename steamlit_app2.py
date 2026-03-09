import streamlit as st
import pandas as pd
import numpy as np
import io
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

# --- 1. SETTINGS & STYLING ---
st.set_page_config(page_title="HeartCare AI", page_icon="💓", layout="wide")

st.markdown("""
    <style>
    .stMetric { padding: 15px; border-radius: 10px; border: 1px solid rgba(128, 128, 128, 0.2); }
    [data-testid="stForm"] { border: 1px solid rgba(128, 128, 128, 0.3); padding: 25px; border-radius: 15px; }
    </style>
    """, unsafe_allow_html=True)

# --- Initialize Session Memory for Patient History ---
if 'patient_history' not in st.session_state:
    st.session_state.patient_history = []

# --- 2. DATA & MODEL (CACHED) ---
@st.cache_resource
def load_and_train():
    df = pd.read_csv('processed.cleveland.data', header=None)
    df.replace('?', pd.NA, inplace=True)
    df.dropna(inplace=True)
    df = df.astype(float)
    
    df[13] = df[13].apply(lambda x: 0 if x == 0 else 1)
    
    # Calculate Baseline Averages for the new Patient Chart
    healthy_avg = df[df[13] == 0].mean()
    risk_avg = df[df[13] == 1].mean()
    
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
    report = classification_report(y_test, y_pred, output_dict=True)
    
    return model, scaler, acc, cm, report, feature_names, healthy_avg, risk_avg

model, scaler, accuracy, conf_matrix, class_report, feature_names, healthy_avg, risk_avg = load_and_train()

# --- 3. DASHBOARD UI ---
st.title("🩺 HeartCare AI Diagnostic Portal")
st.write("Professional-grade cardiac risk assessment tool.")

# ADDED A THIRD TAB FOR HISTORY
tab1, tab2, tab3 = st.tabs(["📋 Patient Assessment", "📊 System Metrics", "📁 Patient History Log"])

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
        p_input = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
        p_scaled = scaler.transform(p_input)
        
        prediction = model.predict(p_scaled)[0]
        prob = model.predict_proba(p_scaled)[0][1]
        risk_status = "HIGH" if prediction == 1 else "LOW"
        
        # --- SAVE TO SESSION HISTORY ---
        st.session_state.patient_history.append({
            "Age": age, "Sex": "M" if sex == 1 else "F",
            "BP": trestbps, "Cholesterol": chol, "Max HR": thalach,
            "Risk Status": risk_status,
            "Probability": f"{prob*100:.1f}%"
        })
        
        st.divider()
        res_col1, res_col2 = st.columns([1, 2])
        
        with res_col1:
            st.subheader("Analysis Results")
            if prediction == 1:
                st.error(f"**{risk_status} RISK DETECTED**")
            else:
                st.success(f"**{risk_status} RISK DETECTED**")
            st.metric("Probability Factor", f"{prob*100:.1f}%")
            
            # PDF GENERATOR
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
                p.save()
                buffer.seek(0)
                return buffer

            st.download_button("📥 Download Clinical PDF Report", data=create_pdf_report(), file_name=f"Report_{age}_{risk_status}.pdf", mime="application/pdf")

        with res_col2:
            st.subheader("Patient vs. Clinical Baseline")
            st.write("Comparing this patient's vitals against the historical database averages.")
            
            # --- NEW DYNAMIC PATIENT CHART ---
            comp_df = pd.DataFrame({
                'This Patient': [age, trestbps, chol, thalach],
                'Typical Low Risk Patient': [healthy_avg.iloc[0], healthy_avg.iloc[3], healthy_avg.iloc[4], healthy_avg.iloc[7]],
                'Typical High Risk Patient': [risk_avg.iloc[0], risk_avg.iloc[3], risk_avg.iloc[4], risk_avg.iloc[7]]
            }, index=['Age', 'Resting BP', 'Cholesterol', 'Max HR'])
            
            st.bar_chart(comp_df)

with tab2:
    st.header("Model Performance & Logic")
    t1, t2 = st.columns(2)
    
    with t1:
        st.metric("Algorithm Training Accuracy", f"{accuracy*100:.2f}%")
        st.write("**Key Drivers (Feature Importance)**")
        importances = model.feature_importances_
        sorted_idx = np.argsort(importances)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.barh([feature_names[i] for i in sorted_idx], importances[sorted_idx], color='#ff4b4b')
        st.pyplot(fig)

    with t2:
        st.write("**Confusion Matrix**")
        cm_df = pd.DataFrame(conf_matrix, columns=["Predicted 0", "Predicted 1"], index=["Actual 0", "Actual 1"])
        st.dataframe(cm_df, use_container_width=True)

        st.write("**Classification Report**")
        report_df = pd.DataFrame(class_report).transpose()
        st.dataframe(report_df, use_container_width=True)

# --- NEW TAB 3: PATIENT HISTORY LOG ---
with tab3:
    st.header("Session Patient Log & Summary")
    
    if len(st.session_state.patient_history) > 0:
        # Convert memory list to a dataframe
        history_df = pd.DataFrame(st.session_state.patient_history)
        
        # Show top summary metrics
        sum1, sum2, sum3 = st.columns(3)
        sum1.metric("Total Patients Assessed", len(history_df))
        sum2.metric("High Risk Cases Detected", len(history_df[history_df["Risk Status"] == "HIGH"]))
        sum3.metric("Low Risk Cases Detected", len(history_df[history_df["Risk Status"] == "LOW"]))
        
        st.divider()
        st.write("**Detailed Patient Database**")
        st.dataframe(history_df, use_container_width=True)
        
    else:
        st.info("No patients have been assessed in this session yet. Go to the 'Patient Assessment' tab and run a prediction to start logging data!")
