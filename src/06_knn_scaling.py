from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import create_preprocessor

# Project paths
project_path = Path(__file__).resolve().parents[1]
results_path = project_path / "results" / "scaling"
results_path.mkdir(parents=True, exist_ok=True)

# Load training data only
df = pd.read_csv(project_path / "data" / "train.csv")

X = df.drop(columns=["class"])
y = df["class"]

# Use the same cross-validation as baseline
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc"
}

# Scaling configurations
experiments = {
    "KNN Raw": "none",
    "KNN Standard": "standard",
    "KNN Robust": "robust"
}

summary = []

for name, scaling in experiments.items():

    print(f"\n========== {name} ==========")

    model = Pipeline([
        ("preprocessing", create_preprocessor(scaling)),
        ("classifier", KNeighborsClassifier(n_neighbors=5))
    ])

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=True
    )

    row = {"Model": name}

    for metric in scoring:
        mean_score = scores[f"test_{metric}"].mean()
        row[metric] = mean_score

        print(f"{metric}: {mean_score:.4f}")

    summary.append(row)

    pd.DataFrame(scores).to_csv(
        results_path / f"{scaling}_cv_results.csv",
        index=False
    )

# Save summary
summary_df = pd.DataFrame(summary)
summary_df.to_csv(results_path / "summary.csv", index=False)

print("\n========== FINAL COMPARISON ==========")
print(summary_df.to_string(index=False))

# Plot model comparison
summary_df.set_index("Model")[
    ["precision", "recall", "f1", "roc_auc"]
].plot(
    kind="bar",
    figsize=(10, 6),
    rot=0
)

plt.title("Effect of Feature Scaling on KNN")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    results_path / "scaling_comparison.png",
    dpi=300
)

plt.close()

print("\nScaling experiment completed successfully!")