import pandas as pd

df = pd.read_csv("data/processed/churn_processed.csv")
print("FEATURES =", list(df.drop(columns=["Churn"]).columns))
