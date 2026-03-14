# main.py
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title="Customer Churn Prediction API")

# ----------------------
# Load saved preprocessor and model
# ----------------------
preprocessor = joblib.load("models/preprocessor.pkl")  # numeric encoding + scaling
model = joblib.load("models/random_forest.pkl")

# ----------------------
# Define expected JSON input
# ----------------------
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

# ----------------------
# Home route
# ----------------------
@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API"}

# ----------------------
# Predict route
# ----------------------
@app.post("/predict")
def predict(data: CustomerData):
    # Convert to DataFrame
    df = pd.DataFrame([data.dict()])

    # Apply preprocessing
    X = preprocessor.transform(df)

    # Predict
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0][1]

    return {
        "churn_probability": round(float(probability), 3),
        "prediction": "Yes" if prediction == 1 else "No"
    }