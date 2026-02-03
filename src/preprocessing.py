import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Convert TotalCharges to numeric (it has blanks)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Fill missing TotalCharges with median
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Encode target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Drop customerID (identifier, not feature)
    df.drop(columns=["customerID"], inplace=True)

    # Encode categorical features
    cat_cols = df.select_dtypes(include="object").columns
    encoder = LabelEncoder()
    for col in cat_cols:
        df[col] = encoder.fit_transform(df[col])

    return df
