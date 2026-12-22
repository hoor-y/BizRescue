from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from preprocessing import create_preprocessor

# Load training data
project_path = Path(__file__).resolve().parents[1]
df = pd.read_csv(project_path / "data" / "train.csv")

X = df.drop(columns=["class"])
y = df["class"]

# Temporary validation split
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create preprocessing pipeline
preprocessor = create_preprocessor(scaling="standard")

# Learn preprocessing parameters from sub-training data
X_train_processed = preprocessor.fit_transform(X_train)

# Apply the same parameters to validation data
X_val_processed = preprocessor.transform(X_val)

print("========== PREPROCESSING CHECK ==========")

print("Training shape:", X_train_processed.shape)
print("Validation shape:", X_val_processed.shape)

print("Missing values before:", X_train.isna().sum().sum())
print("Missing values after:", np.isnan(X_train_processed).sum())

print("Validation missing values:",
      np.isnan(X_val_processed).sum())

print("\nPreprocessing completed successfully!")