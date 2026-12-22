import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)

def train_and_evaluate_models(data_path="data/customer_churn_data.csv", output_dir="models"):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load data
    df = pd.read_csv(data_path)
    
    # 2. Handle missing values
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
    
    # 3. Features & Target
    X = df.drop(columns=["customerID", "Churn"])
    y = (df["Churn"] == "Yes").astype(int)
    
    # Identify numeric and categorical columns
    numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical_features = [col for col in X.columns if col not in numeric_features]
    
    # Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), categorical_features)
        ]
    )
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42)
    }
    
    results = []
    trained_pipelines = {}
    
    print("=" * 65)
    print("MODEL TRAINING & COMPARATIVE EVALUATION")
    print("=" * 65)
    
    for name, clf in models.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", clf)
        ])
        
        pipe.fit(X_train, y_train)
        trained_pipelines[name] = pipe
        
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc = roc_auc_score(y_test, y_proba)
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "ROC-AUC": roc
        })
        
        print(f"\n--- {name} ---")
        print(f"Accuracy : {acc:.4f} | ROC-AUC: {roc:.4f}")
        print(f"Precision: {prec:.4f} | Recall : {rec:.4f} | F1: {f1:.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
    results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
    print("\n" + "=" * 65)
    print("LEADERBOARD SUMMARY")
    print("=" * 65)
    print(results_df.to_string(index=False))
    
    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = trained_pipelines[best_model_name]
    
    # Save best model
    best_model_path = os.path.join(output_dir, "best_churn_model.pkl")
    joblib.dump(best_pipeline, best_model_path)
    print(f"\nBest model ({best_model_name}) saved to: {best_model_path}")
    
    # Extract Feature Importances if available
    try:
        clf_step = best_pipeline.named_steps["classifier"]
        preprocessor_step = best_pipeline.named_steps["preprocessor"]
        ohe = preprocessor_step.named_transformers_["cat"]
        encoded_cat_names = ohe.get_feature_names_out(categorical_features)
        all_features = numeric_features + list(encoded_cat_names)
        
        if hasattr(clf_step, "feature_importances_"):
            importances = clf_step.feature_importances_
        elif hasattr(clf_step, "coef_"):
            importances = np.abs(clf_step.coef_[0])
        else:
            importances = None
            
        if importances is not None:
            fi_df = pd.DataFrame({
                "Feature": all_features,
                "Importance": importances
            }).sort_values(by="Importance", ascending=False)
            
            fi_path = os.path.join(output_dir, "feature_importance.csv")
            fi_df.to_csv(fi_path, index=False)
            print("\nTop 7 Most Important Drivers of Churn:")
            print(fi_df.head(7).to_string(index=False))
    except Exception as e:
        print(f"Feature importance extraction skipped: {e}")
        
    return results_df

if __name__ == "__main__":
    train_and_evaluate_models()
