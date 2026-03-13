import pandas as pd
import os

# Ensure the output folder exists (safe)
os.makedirs("data/raw/ingested", exist_ok=True)

# Load the original dataset
df = pd.read_csv("data/raw/Churn_Prediction_DataSet.csv")

# Save ingested data
df.to_csv("data/raw/ingested/Churn_Prediction_DataSet.csv", index=False)

print("Dataset ingested successfully")
print("Shape:", df.shape)