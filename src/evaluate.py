import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

PROCESSED_PATH = "data/processed/churn_processed.csv"
MODEL_PATH = "models/churn_model.joblib"

def main():
    df = pd.read_csv(PROCESSED_PATH)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = joblib.load(MODEL_PATH)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    os.makedirs("models/figures", exist_ok=True)

    # Confusion Matrix
    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.title("Churn Confusion Matrix")
    plt.tight_layout()
    plt.savefig("models/figures/confusion_matrix.png", dpi=200)
    plt.close()
    print("✅ Saved models/figures/confusion_matrix.png")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Churn Model")
    plt.legend()
    plt.tight_layout()
    plt.savefig("models/figures/roc_curve.png", dpi=200)
    plt.close()
    print("✅ Saved models/figures/roc_curve.png")

if __name__ == "__main__":
    main()
