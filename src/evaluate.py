import pandas as pd
import joblib
from sklearn.metrics import accuracy_score

X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv")

model = joblib.load("models/random_forest.pkl")

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)

print("Model Accuracy:", accuracy)