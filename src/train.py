import os
import joblib
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

PROCESSED_PATH = "data/processed/churn_processed.csv"
MODEL_PATH = "models/churn_model.joblib"
METRICS_PATH = "models/metrics.txt"

def main():
    df = pd.read_csv(PROCESSED_PATH)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=2000)) 
])

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    report = classification_report(y_test, preds)

    os.makedirs("models", exist_ok=True)

    joblib.dump(pipeline, MODEL_PATH)

    with open(METRICS_PATH, "w") as f:
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"ROC-AUC: {auc:.4f}\n\n")
        f.write(report)

    print("✅ Model saved to:", MODEL_PATH)
    print("✅ Metrics saved to:", METRICS_PATH)
    print(f"Accuracy: {acc:.4f} | ROC-AUC: {auc:.4f}")

if __name__ == "__main__":
    main()
