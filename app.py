import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Customer Churn Prediction & Analysis",
    page_icon="📊",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 15px;
        border: 1px solid #e9ecef;
    }
</style>
""", unsafe_allow_html=True)

st.title("📊 Customer Churn Analysis & Risk Scoring Dashboard")
st.markdown("Analyze customer churn drivers and score churn risk in real-time using machine learning.")

tabs = st.tabs(["🎯 Live Churn Prediction", "📈 Exploratory Data Analysis", "🏆 Model Insights"])

MODEL_PATH = "models/best_churn_model.pkl"
DATA_PATH = "data/customer_churn_data.csv"
FI_PATH = "models/feature_importance.csv"

# --- TAB 1: Real-time Prediction ---
with tabs[0]:
    st.subheader("Customer Profile & Risk Assessment")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("##### 👤 Demographics")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (Months with company)", min_value=1, max_value=72, value=12)

    with col2:
        st.markdown("##### 🌐 Subscribed Services")
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"] if phone_service == "Yes" else ["No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        
        if internet_service != "No":
            online_sec = st.selectbox("Online Security", ["No", "Yes"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes"])
        else:
            online_sec = "No internet service"
            online_backup = "No internet service"
            tech_support = "No internet service"
            streaming_tv = "No internet service"
            streaming_movies = "No internet service"

    with col3:
        st.markdown("##### 💳 Contract & Account Details")
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        )
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=150.0, value=75.0, step=1.0)
        total_charges = st.number_input("Total Charges ($)", min_value=18.0, max_value=10000.0, value=float(monthly_charges * tenure), step=10.0)

    if st.button("🚀 Calculate Churn Risk", type="primary", use_container_width=True):
        if not os.path.exists(MODEL_PATH):
            st.error("Model not found! Please run `python train.py` first.")
        else:
            model = joblib.load(MODEL_PATH)
            input_data = pd.DataFrame([{
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_sec,
                "OnlineBackup": online_backup,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges
            }])
            
            prob = model.predict_proba(input_data)[0][1]
            
            st.divider()
            res_col1, res_col2 = st.columns([1, 2])
            
            with res_col1:
                st.metric("Churn Probability", f"{prob * 100:.1f}%")
                if prob >= 0.6:
                    st.error("🚨 High Churn Risk")
                elif prob >= 0.35:
                    st.warning("⚠️ Moderate Churn Risk")
                else:
                    st.success("✅ Low Churn Risk (Loyal Customer)")
                    
            with res_col2:
                st.markdown("##### Recommended Retention Actions:")
                recommendations = []
                if contract == "Month-to-month":
                    recommendations.append("Offer a discount incentive to upgrade to a 1-year or 2-year contract.")
                if payment_method == "Electronic check":
                    recommendations.append("Encourage automated payment (Credit Card / Bank Transfer) with a billing credit.")
                if tech_support == "No" and internet_service != "No":
                    recommendations.append("Provide free premium tech support onboarding.")
                if tenure < 6:
                    recommendations.append("Deploy proactive customer success check-in during the first 90 days.")
                if not recommendations:
                    recommendations.append("Customer shows healthy engagement. Continue standard loyalty perks.")
                    
                for rec in recommendations:
                    st.markdown(f"- {rec}")

# --- TAB 2: Exploratory Data Analysis ---
with tabs[1]:
    st.subheader("Dataset Exploratory Analysis")
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Customers", f"{len(df):,}")
        c2.metric("Overall Churn Rate", f"{(df['Churn']=='Yes').mean():.1%}")
        c3.metric("Avg Tenure", f"{df['tenure'].mean():.1f} mos")
        c4.metric("Avg Monthly Bill", f"${df['MonthlyCharges'].mean():.2f}")
        
        st.dataframe(df.head(10), use_container_width=True)
        
        eda_img_col1, eda_img_col2 = st.columns(2)
        if os.path.exists("eda_reports/contract_and_internet_churn.png"):
            eda_img_col1.image("eda_reports/contract_and_internet_churn.png", caption="Churn by Contract & Internet Type")
        if os.path.exists("eda_reports/tenure_churn_distribution.png"):
            eda_img_col2.image("eda_reports/tenure_churn_distribution.png", caption="Tenure Distribution by Churn Status")
    else:
        st.info("Run `python generate_data.py` to create the dataset.")

# --- TAB 3: Feature Importance & Drivers ---
with tabs[2]:
    st.subheader("Key Drivers of Customer Churn")
    if os.path.exists(FI_PATH):
        fi_df = pd.read_csv(FI_PATH).head(10)
        
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=fi_df, x="Importance", y="Feature", palette="Blues_r", ax=ax)
        ax.set_title("Top 10 Feature Importances / Coefficients")
        st.pyplot(fig)
        st.table(fi_df)
    else:
        st.info("Run `python train.py` to inspect feature importances.")
