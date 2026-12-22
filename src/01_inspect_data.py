from pathlib import Path
import pandas as pd
from scipy.io import arff

# Dataset path
data_path = Path(__file__).resolve().parents[1] / "data" / "5year.arff"

# Load ARFF dataset
data, metadata = arff.loadarff(data_path)

# Convert data into a Pandas DataFrame
df = pd.DataFrame(data)

# Convert target values into integers
df["class"] = df["class"].map(
    lambda value: int(value)
)

# Display dataset information
print("========== DATASET INFORMATION ==========")
print("Number of records:", df.shape[0])
print("Number of columns:", df.shape[1])
print("Number of features:", df.shape[1] - 1)

# Preview the first five records
print("\n========== FIRST FIVE RECORDS ==========")
print(df[["Attr1", "Attr2", "Attr3", "class"]].head())

# Class distribution
print("\n========== CLASS DISTRIBUTION ==========")
print(df["class"].value_counts())

# Missing values
print("\n========== MISSING VALUES ==========")
print("Total missing values:", df.isna().sum().sum())
print("Rows with missing values:", df.isna().any(axis=1).sum())

# Duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print("Duplicate records:", df.duplicated().sum())