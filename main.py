
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import numpy as np

from pathlib import Path
from tensorflow.keras.models import load_model as load_ann

# Project folder location
BASE_DIR = Path(__file__).resolve().parent

# Load saved models
gbc_model = joblib.load(
    BASE_DIR / "customer_churn_gbc.pkl"
)
ann_model = load_ann(
    BASE_DIR / "customer_churn_ann.keras"
)

preprocessor = joblib.load(
    BASE_DIR / "customer_churn_preprocessor.pkl"
)

# Create FastAPI app
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict customer churn using GBC and ANN",
    version="1.0"
)

# Input data
class CustomerData(BaseModel):
    CreditScore: int
    Geography: str
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.get("/")
def home():
    return {
        "message": "Customer Churn API is running!"
    }


@app.post("/predict")
def predict_churn(data: CustomerData):

    # Encode categorical values
    geography_map = {
        "France": 0,
        "Germany": 1,
        "Spain": 2
    }

    gender_map = {
        "Female": 0,
        "Male": 1
    }

    geography = data.Geography.strip().title()
    gender = data.Gender.strip().title()

    if geography not in geography_map:
        return {"error": "Invalid Geography"}

    if gender not in gender_map:
        return {"error": "Invalid Gender"}

# Prepare input data
input_data = pd.DataFrame([{
    "CreditScore": data.CreditScore,
    "Geography": geography_map[geography],
    "Gender": gender_map[gender],
    "Age": data.Age,
    "Tenure": data.Tenure,
    "Balance": data.Balance,
    "NumOfProducts": data.NumOfProducts,
    "HasCrCard": data.HasCrCard,
    "IsActiveMember": data.IsActiveMember,
    "EstimatedSalary": data.EstimatedSalary
}])

# GBC Prediction
gbc_prediction = int(gbc_model.predict(input_data)[0])

# ANN Prediction
ann_input = preprocessor.transform(input_data)

    ann_probability = float(
        ann_model.predict(ann_input, verbose=0)[0][0]
    )

    ann_prediction = int(ann_probability >= 0.5)

    return {
        "GBC_Prediction": (
            "Churn" if gbc_prediction == 1 else "Not Churn"
        ),
        "ANN_Prediction": (
            "Churn" if ann_prediction == 1 else "Not Churn"
        ),
        "ANN_Probability": round(ann_probability, 4)
    }
