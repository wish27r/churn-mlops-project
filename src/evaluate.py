import os
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json

# Ensure the reports folder exists
os.makedirs("reports", exist_ok=True)

# Load test data
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv")

# Load model
model = joblib.load("models/random_forest.pkl")

# Make predictions
pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, pred)
print("Model Accuracy:", accuracy)

# Save evaluation metrics to a JSON file
metrics = {
    "accuracy": accuracy,
    "classification_report": classification_report(y_test, pred, output_dict=True),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist()
}

with open("reports/evaluation_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Evaluation finished. Metrics saved to 'reports/evaluation_metrics.json'.")