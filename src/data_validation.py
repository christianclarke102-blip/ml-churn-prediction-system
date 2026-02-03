import pandas as pd

REQUIRED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
]

def validate_raw_data(df: pd.DataFrame) -> None:
    # Check required columns
    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Check empty dataset
    if df.empty:
        raise ValueError("Dataset is empty")

    # Check target column
    if df["Churn"].isnull().any():
        raise ValueError("Target column 'Churn' contains missing values")

    print("✅ Data validation passed")
