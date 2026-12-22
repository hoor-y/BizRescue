from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict
)

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from preprocessing import create_preprocessor

# Project paths
project_path = Path(__file__).resolve().parents[1]
results_path = project_path / "results" / "baseline"
results_path.mkdir(parents=True, exist_ok=True)

# Load training data only
df = pd.read_csv(project_path / "data" / "train.csv")

X = df.drop(columns=["class"])
y = df["class"]

# Create baseline pipeline
model = Pipeline([
    ("preprocessing", create_preprocessor(scaling="none")),
    ("classifier", DummyClassifier(strategy="most_frequent"))
])

# Stratified 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc"
}

# Evaluate the baseline
scores = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=scoring,
    return_train_score=True
)

# Save individual fold results
results = pd.DataFrame(scores)
results.to_csv(results_path / "cv_results.csv", index=False)

print("========== BASELINE RESULTS ==========")

for metric in scoring:
    mean_score = scores[f"test_{metric}"].mean()
    std_score = scores[f"test_{metric}"].std()

    print(f"{metric}: {mean_score:.4f} (+/- {std_score:.4f})")

# Out-of-fold predictions
y_pred = cross_val_predict(model, X, y, cv=cv)

# Confusion matrix
cm = confusion_matrix(y, y_pred, labels=[0, 1])

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Non-Bankrupt", "Bankrupt"]
)

display.plot(cmap="Blues")
plt.title("Baseline Confusion Matrix")
plt.tight_layout()
plt.savefig(results_path / "confusion_matrix.png", dpi=300)
plt.close()

print("\nBaseline evaluation completed successfully!")