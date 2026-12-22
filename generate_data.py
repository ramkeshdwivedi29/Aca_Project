import os
import numpy as np
import pandas as pd

def generate_telecom_churn_data(n_samples=5000, random_state=42):
    np.random.seed(random_state)
    
    customer_ids = [f"CUST-{10000 + i}" for i in range(n_samples)]
    gender = np.random.choice(["Male", "Female"], size=n_samples, p=[0.5, 0.5])
    senior_citizen = np.random.choice([0, 1], size=n_samples, p=[0.84, 0.16])
    partner = np.random.choice(["Yes", "No"], size=n_samples, p=[0.48, 0.52])
    dependents = np.random.choice(["Yes", "No"], size=n_samples, p=[0.3, 0.7])
    
    # Tenure in months (1 to 72)
    tenure = np.random.exponential(scale=24, size=n_samples).astype(int) + 1
    tenure = np.clip(tenure, 1, 72)
    
    phone_service = np.random.choice(["Yes", "No"], size=n_samples, p=[0.9, 0.1])
    multiple_lines = []
    for ps in phone_service:
        if ps == "No":
            multiple_lines.append("No phone service")
        else:
            multiple_lines.append(np.random.choice(["Yes", "No"], p=[0.42, 0.58]))
            
    internet_service = np.random.choice(["DSL", "Fiber optic", "No"], size=n_samples, p=[0.34, 0.44, 0.22])
    
    online_security = []
    online_backup = []
    tech_support = []
    streaming_tv = []
    streaming_movies = []
    
    for iserv in internet_service:
        if iserv == "No":
            online_security.append("No internet service")
            online_backup.append("No internet service")
            tech_support.append("No internet service")
            streaming_tv.append("No internet service")
            streaming_movies.append("No internet service")
        else:
            online_security.append(np.random.choice(["Yes", "No"], p=[0.28, 0.72]))
            online_backup.append(np.random.choice(["Yes", "No"], p=[0.34, 0.66]))
            tech_support.append(np.random.choice(["Yes", "No"], p=[0.29, 0.71]))
            streaming_tv.append(np.random.choice(["Yes", "No"], p=[0.38, 0.62]))
            streaming_movies.append(np.random.choice(["Yes", "No"], p=[0.39, 0.61]))
            
    contract = np.random.choice(["Month-to-month", "One year", "Two year"], size=n_samples, p=[0.55, 0.21, 0.24])
    paperless_billing = np.random.choice(["Yes", "No"], size=n_samples, p=[0.59, 0.41])
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n_samples,
        p=[0.34, 0.23, 0.22, 0.21]
    )
    
    # Calculate monthly charges based on services
    base_charge = 20.0
    monthly_charges = []
    for i in range(n_samples):
        charge = base_charge
        if internet_service[i] == "Fiber optic":
            charge += 50.0
        elif internet_service[i] == "DSL":
            charge += 30.0
            
        if online_security[i] == "Yes":
            charge += 10.0
        if online_backup[i] == "Yes":
            charge += 10.0
        if tech_support[i] == "Yes":
            charge += 10.0
        if streaming_tv[i] == "Yes":
            charge += 15.0
        if streaming_movies[i] == "Yes":
            charge += 15.0
            
        charge += np.random.normal(0, 3)
        monthly_charges.append(round(max(18.5, charge), 2))
        
    monthly_charges = np.array(monthly_charges)
    # Total charges with slight noise
    total_charges = np.round(monthly_charges * tenure * np.random.uniform(0.95, 1.05, size=n_samples), 2)
    
    # Logistic probability for churn based on realistic factors
    # Month-to-month, Fiber optic, Electronic check, High MonthlyCharges, Low Tenure increase churn
    logit = -1.2
    logit += (contract == "Month-to-month") * 1.5
    logit -= (contract == "Two year") * 1.8
    logit -= (tenure / 20.0)
    logit += (internet_service == "Fiber optic") * 0.8
    logit += (payment_method == "Electronic check") * 0.6
    logit -= (tech_support == "Yes") * 0.7
    logit -= (online_security == "Yes") * 0.7
    logit += (senior_citizen == 1) * 0.3
    
    prob = 1 / (1 + np.exp(-logit))
    churn = (np.random.rand(n_samples) < prob).astype(int)
    churn_str = np.where(churn == 1, "Yes", "No")
    
    df = pd.DataFrame({
        "customerID": customer_ids,
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Churn": churn_str
    })
    
    # Introduce small missing values in TotalCharges to mirror real datasets
    missing_indices = np.random.choice(n_samples, size=int(n_samples * 0.005), replace=False)
    df.loc[missing_indices, "TotalCharges"] = np.nan
    
    return df

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_telecom_churn_data()
    df.to_csv("data/customer_churn_data.csv", index=False)
    print(f"Data generated successfully: {df.shape[0]} rows, {df.shape[1]} columns.")
    print(f"Churn rate: {(df['Churn'] == 'Yes').mean():.2%}")
