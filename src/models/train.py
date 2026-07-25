from pathlib import Path
import sys

import pandas as pd
import joblib

from src.utils.logger import get_logger

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import load_data
from src.data.preprocess import build_preprocessor

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "churn_kaggle_dataset.csv"

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "churn_pipeline.pkl"

logger = get_logger(__name__)

def main():

    print("=" * 50)
    print("Customer Churn Model Training")
    print("=" * 50)
    logger.info("\nLoading dataset...")

    df = load_data(DATA_PATH)

    print(f"Dataset Shape: {df.shape}")

    print("\nCleaning dataset...")

    # Replace blank strings with missing values
    df["TotalCharges"] = df["TotalCharges"].replace(" ", None)

    # Convert to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"])

    # Remove rows containing missing values
    df = df.dropna()

    print(f"Dataset Shape After Cleaning: {df.shape}")

    print("\nPreparing features and target...")

    # Features
    X = df.drop(columns=["customerID", "Churn"])

    # Target
    y = df["Churn"]

    print(f"Number of Features : {X.shape[1]}")
    print(f"Number of Samples  : {X.shape[0]}")
    print(f"Target Classes     : {y.unique()}")

    print("\nDetecting feature types...")

    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "string"]
    ).columns.tolist()

    print(f"Numerical Features   : {len(numerical_features)}")
    print(f"Categorical Features : {len(categorical_features)}")

    print("\nNumerical Columns:")
    print(numerical_features)

    print("\nCategorical Columns:")
    print(categorical_features)

    print("\nBuilding preprocessing pipeline...")

    preprocessor = build_preprocessor(
        numerical_features,
        categorical_features
    )

    print("Preprocessing pipeline created successfully.")

    print("\nSplitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(f"Training Samples : {X_train.shape[0]}")
    print(f"Testing Samples  : {X_test.shape[0]}")

    print("\nCreating ML pipeline...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000))
        ]
    )

    print("Pipeline created successfully.")

    logger.info("\nTraining model...")

    pipeline.fit(X_train, y_train)

    logger.info("Training completed.")

# -------------------------
# Make Predictions
# -------------------------

    print("\nMaking predictions...")

    y_pred = pipeline.predict(X_test)

    print(f"Predictions generated: {len(y_pred)}")

# -------------------------
# Evaluate Model
# -------------------------

    print("\nEvaluating model...")

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
    y_test,
    y_pred,
    pos_label="Yes"
)

    recall = recall_score(
    y_test,
    y_pred,
    pos_label="Yes"
)

    f1 = f1_score(
    y_test,
    y_pred,
    pos_label="Yes"
)

    print("\nModel Performance")
    print("-" * 30)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    logger.info("\nSaving trained model...")

    MODEL_DIR.mkdir(exist_ok=True)

    joblib.dump(pipeline, MODEL_PATH)

    logger.info("Model saved successfully!")

    print(f"Model location:\n{MODEL_PATH}")

if __name__ == "__main__":
    main()