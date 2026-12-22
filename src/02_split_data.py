from pathlib import Path
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split

# Project paths
project_path = Path(__file__).resolve().parents[1]
data_path = project_path / "data" / "5year.arff"

# Load the dataset
data, metadata = arff.loadarff(data_path)
df = pd.DataFrame(data)

# Convert target to integers
df["class"] = df["class"].map(int)

# Remove exact duplicate records
df = df.drop_duplicates().reset_index(drop=True)

# Check for remaining duplicate input records
X = df.drop(columns=["class"])

if X.duplicated().any():
    raise ValueError("Duplicate input records need further investigation.")

# Create stratified training and testing sets
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["class"]
)

# Save both datasets
train_df.to_csv(project_path / "data" / "train.csv", index=False)
test_df.to_csv(project_path / "data" / "test.csv", index=False)

# Display results
print("========== SPLIT RESULTS ==========")
print("Total unique records:", len(df))
print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print("\nTraining class distribution:")
print(train_df["class"].value_counts())

print("\nTesting class distribution:")
print(test_df["class"].value_counts())

print("\nDatasets saved successfully!")