from pathlib import Path
import sys

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.pkl"


def load_model():
    """
    Load trained ML pipeline.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    print("Loading trained model...")

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully.")

    return model

def create_sample_customer():

    customer = pd.DataFrame(
        {
            "SeniorCitizen": [0],
            "tenure": [12],
            "MonthlyCharges": [85.5],
            "TotalCharges": [1026],

            "gender": ["Female"],
            "Partner": ["Yes"],
            "Dependents": ["No"],
            "PhoneService": ["Yes"],
            "MultipleLines": ["No"],
            "InternetService": ["Fiber optic"],
            "OnlineSecurity": ["No"],
            "OnlineBackup": ["Yes"],
            "DeviceProtection": ["No"],
            "TechSupport": ["No"],
            "StreamingTV": ["Yes"],
            "StreamingMovies": ["Yes"],
            "Contract": ["Month-to-month"],
            "PaperlessBilling": ["Yes"],
            "PaymentMethod": ["Electronic check"],
        }
    )

    return customer


def predict_customer(model, customer):

    prediction = model.predict(customer)[0]

    probability = model.predict_proba(customer)[0]

    print("\nPrediction")
    print("-" * 30)

    print(f"Customer will churn : {prediction}")

    print(f"Probability (No)  : {probability[0]:.4f}")
    print(f"Probability (Yes) : {probability[1]:.4f}")


def main():

    print("=" * 50)
    print("Customer Churn Prediction")
    print("=" * 50)

    model = load_model()

    customer = create_sample_customer()

    print("\nCustomer Information")
    print(customer)

    predict_customer(model, customer)


if __name__ == "__main__":
    main()