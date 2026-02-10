import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- Page Config ---
st.set_page_config(page_title="RiskCore | Credit Decisioning", layout="wide", page_icon="🏦")

# --- Custom CSS for Professional UI ---
st.markdown("""
    <style>
    [data-testid="stMetricValue"] { font-size: 28px; color: #1e3a8a; }
    .status-card { padding: 20px; border-radius: 10px; color: white; font-weight: bold; text-align: center; }
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] { height: 50px; white-space: pre-wrap; background-color: #f0f2f6; border-radius: 5px; padding: 10px; }
    .stTabs [aria-selected="true"] { background-color: #1e3a8a; color: white; }
    </style>
    """, unsafe_allow_html=True)

# --- Asset Loader ---
@st.cache_resource
def load_assets():
    try:
        with open('models/xgboost_model.pkl', 'rb') as f: model = pickle.load(f)
        with open('models/scaler.pkl', 'rb') as f: scaler = pickle.load(f)
        with open('models/features.pkl', 'rb') as f: feature_names = pickle.load(f)
        return model, scaler, feature_names
    except: return None, None, None

model, scaler, feature_names = load_assets()

# --- Logic ---
def get_risk_tier(prob):
    score = (1 - prob) * 100
    if score >= 80: return "Tier A (Low Risk)", "#22c55e", "✅ APPROVE"
    elif score >= 50: return "Tier B (Mid Risk)", "#f59e0b", "⚠️ REVIEW"
    return "Tier C (High Risk)", "#ef4444", "❌ REJECT"

# --- Main Dashboard ---
st.title("🏦 RiskCore™ Decision Support System")
st.caption("AI-Driven Credit Risk Assessment | XGBoost Engine v2.4")

if not model:
    st.error("System Offline: Model files missing.")
    st.stop()

with st.sidebar:
    st.header("📥 Data Intake")
    uploaded_file = st.file_uploader("Upload Batch File (Excel)", type=["xlsx"])
    st.divider()
    st.info("Current Policy: Automated rejection for Tier C profiles.")

if uploaded_file:
    df = pd.read_excel(uploaded_file)
    
    # Run Inference
    X_scaled = scaler.transform(df[feature_names])
    probs = model.predict_proba(X_scaled)[:, 1]
    
    df['Risk_Prob'] = probs
    df['Score'] = (1 - probs) * 100
    df_results = []
    for p in probs:
        df_results.append(get_risk_tier(p))
    
    df['Tier'], df['Color'], df['Decision'] = zip(*df_results)

    # --- Tabbed Interface ---
    tab_summary, tab_lookup, tab_policy = st.tabs(["📊 PORTFOLIO ANALYTICS", "👤 INDIVIDUAL ADJUDICATION", "⚖️ POLICY SIMULATOR"])

    with tab_summary:
        st.subheader("Executive Portfolio Summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Batch Count", f"{len(df)} Apps")
        m2.metric("Portfolio Score", f"{df['Score'].mean():.1f}")
        m3.metric("Exposure Ratio", f"{(df['Risk_Prob'].mean()*100):.1f}%")
        m4.metric("Approval Yield", f"{(df['Decision'] == '✅ APPROVE').mean():.1%}")

        st.divider()
        col_a, col_b = st.columns([2, 1])
        with col_a:
            st.markdown("#### Application Ledger")
            # Cleaning display for the bank manager
            display_cols = ['ID', 'LIMIT_BAL', 'Score', 'Tier', 'Decision']
            st.dataframe(df[display_cols].style.map(lambda x: f'color: {df.loc[df["Decision"]==x, "Color"].iloc[0] if x in ["✅ APPROVE", "❌ REJECT", "⚠️ REVIEW"] else ""}; font-weight: bold', subset=['Decision']), width='stretch')
        
        with col_b:
            st.markdown("#### Risk Distribution")
            fig, ax = plt.subplots(figsize=(6, 6))
            df['Tier'].value_counts().plot.pie(colors=['#22c55e', '#ef4444', '#f59e0b'], autopct='%1.0f%%', ax=ax)
            ax.set_ylabel("")
            st.pyplot(fig)

    with tab_lookup:
        st.subheader("Loan Officer Review Panel")
        selected_id = st.selectbox("Select Application ID", df['ID'].unique())
        user = df[df['ID'] == selected_id].iloc[0]

        row1_c1, row1_c2 = st.columns([1, 2])
        with row1_c1:
            st.markdown(f"""
                <div style="background-color: {user['Color']}; padding: 30px; border-radius: 15px; text-align: center;">
                    <h1 style="color: white; margin: 0; font-size: 60px;">{user['Score']:.0f}</h1>
                    <p style="color: white; margin: 0; opacity: 0.8;">CREDIT SCORE</p>
                    <hr style="border-color: rgba(255,255,255,0.2)">
                    <h3 style="color: white; margin: 0;">{user['Decision']}</h3>
                </div>
                """, unsafe_allow_html=True)
            
            st.write("")
            with st.expander("Customer Snapshot"):
                st.write(f"**Limit:** ${user['LIMIT_BAL']:,}")
                st.write(f"**Age:** {user['AGE']}")
                st.write(f"**Tier:** {user['Tier']}")

        with row1_c2:
            st.markdown("#### Primary Decision Drivers")
            # Getting top 5 specific features for the model
            importances = pd.Series(model.feature_importances_, index=feature_names).sort_values().tail(10)
            fig, ax = plt.subplots(figsize=(10, 5))
            importances.plot(kind='barh', color='#1e3a8a', ax=ax)
            ax.set_title("Neural Impact Weights")
            st.pyplot(fig)

    with tab_policy:
        st.subheader("Decision Stress-Testing")
        st.write("Simulate profile changes to test model sensitivity.")
        
        p1, p2, p3 = st.columns(3)
        s_limit = p1.slider("Requested Limit", 5000, 1000000, 50000)
        s_pay = p2.selectbox("Most Recent Pay Status", [-1, 0, 1, 2, 3], format_func=lambda x: f"Month Delay: {x}" if x > 0 else "On Time")
        s_age = p3.number_input("Applicant Age", 18, 90, 30)

        # Mock simulation
        sim_data = pd.DataFrame([[0]*len(feature_names)], columns=feature_names)
        sim_data['LIMIT_BAL'] = s_limit
        sim_data['PAY_0'] = s_pay
        sim_data['AGE'] = s_age
        
        sim_prob = model.predict_proba(scaler.transform(sim_data))[0, 1]
        s_score = (1 - sim_prob) * 100
        s_tier, s_col, s_dec = get_risk_tier(sim_prob)

        st.markdown(f"""
            <div style="border: 2px solid {s_col}; padding: 20px; border-radius: 10px; text-align: center; margin-top: 20px;">
                <h3 style="color: {s_col};">Simulated Decision: {s_dec}</h3>
                <p>Calculated Score: <strong>{s_score:.1f}</strong></p>
            </div>
            """, unsafe_allow_html=True)

else:
    # Onboarding view
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    c1.info("📊 **Upload Batch**\nProcesses thousands of IDs in seconds.")
    c2.warning("🔍 **Explainable AI**\nUnderstands why specific users are flagged.")
    c3.success("🛡️ **Policy Control**\nTest new risk rules without affecting production.")
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135706.png", width=200)