from pathlib import Path
import joblib
from fastapi import FastAPI
import pandas as pd
from src.api.schemas import CustomerData


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.pkl"

app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0",
    description="Predict whether a telecom customer will churn."
)

print("Loading trained model...")

model = joblib.load(MODEL_PATH)

print("Model Loaded Successfully!")

@app.get("/")
def home():

    return {
        "message": "Customer Churn Prediction API is Running!"
    }

@app.post("/predict")
def predict(customer: CustomerData):

    customer_df = pd.DataFrame([customer.model_dump()])

    prediction = model.predict(customer_df)[0]

    probability = model.predict_proba(customer_df)[0]

    return {

        "prediction": prediction,

        "probability_no": round(float(probability[0]),4),

        "probability_yes": round(float(probability[1]),4)

    }