import pandas as pd

# load dataset
df = pd.read_csv("data/raw/Churn_Prediction_DataSet.csv")

print("Dataset Loaded Successfully")
print("Shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumns:")
print(df.columns)