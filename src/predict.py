import joblib
import pandas as pd

# Load model and preprocessor
model = joblib.load("models/random_forest.pkl")
preprocessor = joblib.load("models/preprocessor.pkl")

# Example customer (same features as dataset except Churn)
data = {
    "gender": ["Male"],
    "SeniorCitizen": [0],
    "Partner": ["No"],
    "Dependents": ["No"],
    "tenure": [12],
    "PhoneService": ["Yes"],
    "MultipleLines": ["No"],
    "InternetService": ["DSL"],
    "OnlineSecurity": ["No"],
    "OnlineBackup": ["Yes"],
    "DeviceProtection": ["No"],
    "TechSupport": ["No"],
    "StreamingTV": ["No"],
    "StreamingMovies": ["No"],
    "Contract": ["Month-to-month"],
    "PaperlessBilling": ["Yes"],
    "PaymentMethod": ["Electronic check"],
    "MonthlyCharges": [60],
    "TotalCharges": [720]
}

df = pd.DataFrame(data)

# preprocess
X = preprocessor.transform(df)

# predict
prediction = model.predict(X)

if prediction[0] == 1:
    print("Customer will churn")
else:
    print("Customer will stay")