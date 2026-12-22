import os
import joblib
import pandas as pd

def predict_churn(customer_data: dict, model_path="models/best_churn_model.pkl"):
    """
    Predicts churn risk and churn probability for a customer dictionary or DataFrame.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Run train.py first.")
        
    model = joblib.load(model_path)
    df = pd.DataFrame([customer_data])
    
    # Handle TotalCharges if not provided
    if "TotalCharges" not in df.columns or pd.isna(df["TotalCharges"].iloc[0]):
        df["TotalCharges"] = df["MonthlyCharges"] * df["tenure"]
        
    prob = model.predict_proba(df)[0][1]
    prediction = "Churn Risk (Yes)" if prob >= 0.5 else "Retain (No)"
    
    risk_level = "Low"
    if prob >= 0.7:
        risk_level = "High"
    elif prob >= 0.4:
        risk_level = "Medium"
        
    return {
        "churn_probability": round(float(prob), 4),
        "prediction": prediction,
        "risk_level": risk_level
    }

if __name__ == "__main__":
    # Test cases: High-risk customer vs Low-risk customer
    sample_high_risk = {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.50,
        "TotalCharges": 191.00
    }
    
    sample_low_risk = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 48,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 55.20,
        "TotalCharges": 2649.60
    }
    
    print("Testing Sample High Risk Customer:")
    res_high = predict_churn(sample_high_risk)
    print(res_high)
    
    print("\nTesting Sample Low Risk Customer:")
    res_low = predict_churn(sample_low_risk)
    print(res_low)
