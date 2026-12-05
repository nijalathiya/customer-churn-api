from fastapi.responses import FileResponse
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path
from tensorflow.keras.models import load_model as load_ann


# ---------------------------------
# 1. Project Folder
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parent


# ---------------------------------
# 2. Load Saved Models
# ---------------------------------

# Load GBC Model
gbc_model = joblib.load(
    BASE_DIR / "customer_churn_gbc.pkl"
)

# Load ANN Model
ann_model = load_ann(
    BASE_DIR / "customer_churn_ann.keras"
)

# Load ANN Preprocessor
preprocessor = joblib.load(
    BASE_DIR / "customer_churn_preprocessor.pkl"
)


# ---------------------------------
# 3. Create FastAPI Application
# ---------------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict Customer Churn using GBC and ANN",
    version="1.0"
)


# ---------------------------------
# 4. Customer Input Data
# ---------------------------------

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


# ---------------------------------
# 5. Encoding Dictionaries
# ---------------------------------

geography_map = {
    "France": 0,
    "Germany": 1,
    "Spain": 2
}

gender_map = {
    "Female": 0,
    "Male": 1
}


# ---------------------------------
# 6. Home Route
# ---------------------------------

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE_DIR / "index.html")
    
# ---------------------------------
# 7. Prediction Route
# ---------------------------------

@app.post("/predict")
def predict_churn(data: CustomerData):

    # Convert input to standard format
    geography = data.Geography.strip().title()
    gender = data.Gender.strip().title()

    # Validate Geography
    if geography not in geography_map:
        raise HTTPException(
            status_code=400,
            detail="Geography must be France, Germany or Spain"
        )

    # Validate Gender
    if gender not in gender_map:
        raise HTTPException(
            status_code=400,
            detail="Gender must be Female or Male"
        )

    # ---------------------------------
    # 8. Prepare Customer Input
    # ---------------------------------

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


    # ---------------------------------
    # 9. GBC Prediction
    # ---------------------------------

    gbc_prediction = int(
        gbc_model.predict(input_data)[0]
    )


    # ---------------------------------
    # 10. ANN Preprocessing
    # ---------------------------------

    ann_input = preprocessor.transform(input_data)


    # ---------------------------------
    # 11. ANN Prediction
    # ---------------------------------

    ann_probability = float(
        ann_model.predict(
            ann_input,
            verbose=0
        )[0][0]
    )

    ann_prediction = int(
        ann_probability >= 0.5
    )


    # ---------------------------------
    # 12. Final Result
    # ---------------------------------

    return {

        "GBC_Prediction":
            "Churn" if gbc_prediction == 1 else "Not Churn",

        "ANN_Prediction":
            "Churn" if ann_prediction == 1 else "Not Churn",

        "ANN_Probability":
            round(ann_probability, 4)

    }
