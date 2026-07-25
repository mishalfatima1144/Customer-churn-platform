from pathlib import Path
import sys

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import load_data

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "churn_kaggle_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.pkl"


def main():

    print("=" * 50)
    print("Customer Churn Model Evaluation")
    print("=" * 50)

    print("\nLoading dataset...")

    df = load_data(DATA_PATH)

    df["TotalCharges"] = df["TotalCharges"].replace(" ", None)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"])
    df = df.dropna()

    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Loading trained model...")

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully.")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label="Yes")
    recall = recall_score(y_test, y_pred, pos_label="Yes")
    f1 = f1_score(y_test, y_pred, pos_label="Yes")

    print("\nModel Performance")
    print("-" * 30)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nClassification Report")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    main()