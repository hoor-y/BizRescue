from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from preprocessing import create_preprocessor
from knn_scratch import KNNScratch

# Project paths
project_path = Path(__file__).resolve().parents[1]
results_path = project_path / "results" / "knn_scratch"
results_path.mkdir(parents=True, exist_ok=True)

# Load training data only
df = pd.read_csv(project_path / "data" / "train.csv")

X = df.drop(columns=["class"])
y = df["class"]

# Internal validation split
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Apply identical preprocessing
preprocessor = create_preprocessor("robust")

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)

# Custom KNN
scratch = KNNScratch(k=5)
scratch.fit(X_train, y_train)

scratch_scores = scratch.predict_proba(X_val)[:, 1]
scratch_pred = (scratch_scores > 0.5).astype(int)

# Library KNN
library = KNeighborsClassifier(
    n_neighbors=5,
    weights="uniform",
    metric="euclidean",
    algorithm="brute"
)

library.fit(X_train, y_train)

library_pred = library.predict(X_val)
library_scores = library.predict_proba(X_val)[:, 1]

# Compare predictions
agreement = np.mean(scratch_pred == library_pred)

print("========== KNN VERIFICATION ==========")
print(f"Prediction agreement: {agreement * 100:.2f}%")
print("Different predictions:",
      np.sum(scratch_pred != library_pred))

print("Matching scores:",
      np.allclose(scratch_scores, library_scores))

# Compare evaluation metrics
summary = []

for name, pred, scores in [
    ("KNN From Scratch", scratch_pred, scratch_scores),
    ("Scikit-learn KNN", library_pred, library_scores)
]:

    summary.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, pred),
        "Precision": precision_score(
            y_val, pred, zero_division=0
        ),
        "Recall": recall_score(
            y_val, pred, zero_division=0
        ),
        "F1": f1_score(y_val, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_val, scores)
    })

summary_df = pd.DataFrame(summary)

print("\n========== MODEL COMPARISON ==========")
print(summary_df.to_string(index=False))

summary_df.to_csv(
    results_path / "verification_summary.csv",
    index=False
)

# Save individual predictions
pd.DataFrame({
    "Actual": y_val.to_numpy(),
    "Scratch_Prediction": scratch_pred,
    "Library_Prediction": library_pred,
    "Scratch_Score": scratch_scores,
    "Library_Score": library_scores
}).to_csv(
    results_path / "prediction_comparison.csv",
    index=False
)

print("\nKNN verification completed!")