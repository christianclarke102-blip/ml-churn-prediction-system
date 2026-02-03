import os
import pandas as pd

from src.data_validation import validate_raw_data
from src.preprocessing import preprocess

RAW_PATH = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"

PROCESSED_PATH = "data/processed/churn_processed.csv"

def main():
    df = pd.read_csv(RAW_PATH)

    validate_raw_data(df)

    df_processed = preprocess(df)

    os.makedirs("data/processed", exist_ok=True)
    df_processed.to_csv(PROCESSED_PATH, index=False)

    print(f"✅ Processed data saved to {PROCESSED_PATH}")

if __name__ == "__main__":
    main()
