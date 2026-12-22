import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual style
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = 'Arial'

def run_eda(data_path="data/customer_churn_data.csv", output_dir="eda_reports"):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    print("=" * 60)
    print("CUSTOMER CHURN EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)
    
    print("\n--- Basic Dataset Info ---")
    print(f"Total Rows: {df.shape[0]}, Total Columns: {df.shape[1]}")
    print("\nMissing values:")
    missing = df.isnull().sum()
    print(missing[missing > 0])
    
    print("\n--- Target Variable Distribution ---")
    churn_counts = df['Churn'].value_counts()
    churn_pct = df['Churn'].value_counts(normalize=True) * 100
    for val in churn_counts.index:
        print(f"  {val}: {churn_counts[val]} ({churn_pct[val]:.2f}%)")
        
    # 1. Churn Distribution Pie / Bar Chart
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x='Churn', palette=['#2b5c8f', '#d9534f'], ax=ax)
    ax.set_title("Customer Churn Distribution", fontsize=14, fontweight='bold')
    ax.set_ylabel("Customer Count")
    for p in ax.patches:
        height = p.get_height()
        ax.annotate(f'{height}\n({height/len(df):.1%})',
                    (p.get_x() + p.get_width() / 2., height / 2),
                    ha='center', va='center', color='white', fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "churn_distribution.png"), dpi=200)
    plt.close()
    
    # 2. Tenure vs Churn
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(data=df, x='tenure', hue='Churn', kde=True, bins=30, palette=['#2b5c8f', '#d9534f'], ax=ax)
    ax.set_title("Tenure (Months) Distribution by Churn Status", fontsize=14, fontweight='bold')
    ax.set_xlabel("Tenure (Months)")
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "tenure_churn_distribution.png"), dpi=200)
    plt.close()
    
    # 3. Monthly Charges vs Churn
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.kdeplot(data=df, x='MonthlyCharges', hue='Churn', common_norm=False, fill=True, palette=['#2b5c8f', '#d9534f'], ax=ax)
    ax.set_title("Monthly Charges Density by Churn Status", fontsize=14, fontweight='bold')
    ax.set_xlabel("Monthly Charges ($)")
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "monthly_charges_churn.png"), dpi=200)
    plt.close()
    
    # 4. Churn by Contract Type & Internet Service
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.countplot(data=df, x='Contract', hue='Churn', palette=['#2b5c8f', '#d9534f'], ax=axes[0])
    axes[0].set_title("Churn Rate by Contract Type", fontweight='bold')
    axes[0].tick_params(axis='x', rotation=15)
    
    sns.countplot(data=df, x='InternetService', hue='Churn', palette=['#2b5c8f', '#d9534f'], ax=axes[1])
    axes[1].set_title("Churn Rate by Internet Service", fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "contract_and_internet_churn.png"), dpi=200)
    plt.close()
    
    # Key insights output
    print(f"\nAll charts exported to '{output_dir}/'")
    print("EDA Complete!")

if __name__ == "__main__":
    run_eda()
