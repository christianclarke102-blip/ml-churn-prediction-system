import pandas as pd

PROCESSED_PATH = "data/processed/churn_processed.csv"

def get_feature_names():
    df = pd.read_csv(PROCESSED_PATH)
    return list(df.drop(columns=["Churn"]).columns)
