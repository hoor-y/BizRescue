from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import create_preprocessor

# Project paths
project_path = Path(__file__).resolve().parents[1]

results_path = project_path / "results" / "feature_selection"
results_path.mkdir(parents=True, exist_ok=True)

# Load training data only
df = pd.read_csv(project_path / "data" / "train.csv")

X = df.drop(columns=["class"])
y = df["class"]

# Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(
        precision_score, zero_division=0
    ),
    "recall": make_scorer(
        recall_score, zero_division=0
    ),
    "f1": make_scorer(
        f1_score, zero_division=0
    ),
    "roc_auc": "roc_auc"
}

# Models
models = {
    "KNN": (
        KNeighborsClassifier(n_neighbors=5),
        "robust"
    ),

    "Decision Tree": (
        DecisionTreeClassifier(random_state=42),
        "none"
    ),

    "Random Forest": (
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),
        "none"
    )
}

# Feature selection configurations
feature_counts = [64, 20, 10]

summary = []

# Run experiments
for name, (classifier, scaling) in models.items():

    for k in feature_counts:

        print(f"\n========== {name} - {k} Features ==========")

        selector = (
            "passthrough"
            if k == 64
            else SelectKBest(score_func=f_classif, k=k)
        )

        model = Pipeline([
            ("preprocessing", create_preprocessor(scaling)),
            ("selector", selector),
            ("classifier", classifier)
        ])

        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            return_estimator=True
        )

        row = {
            "Model": name,
            "Features": k
        }

        for metric in scoring:

            mean_score = scores[f"test_{metric}"].mean()

            row[metric] = mean_score

            print(f"{metric}: {mean_score:.4f}")

        summary.append(row)

        filename = name.lower().replace(" ", "_")

        # Save cross-validation scores
        fold_results = {
            key: value
            for key, value in scores.items()
            if key != "estimator"
        }

        pd.DataFrame(fold_results).to_csv(
            results_path / f"{filename}_{k}_cv.csv",
            index=False
        )

        # Track selected features across folds
        if k != 64:

            selected_counts = Counter()

            for estimator in scores["estimator"]:

                selected = estimator.named_steps["selector"]

                selected_features = X.columns[
                    selected.get_support()
                ]

                selected_counts.update(selected_features)

            feature_df = pd.DataFrame(
                selected_counts.most_common(),
                columns=["Feature", "Selection Frequency"]
            )

            feature_df.to_csv(
                results_path / f"{filename}_{k}_selected.csv",
                index=False
            )

# Save summary
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    results_path / "feature_selection_summary.csv",
    index=False
)

print("\n========== FINAL FEATURE SELECTION RESULTS ==========")
print(summary_df.to_string(index=False))

# Plot comparison
plot_data = summary_df.pivot(
    index="Features",
    columns="Model",
    values="f1"
)

plot_data.plot(
    kind="bar",
    figsize=(10, 6),
    rot=0
)

plt.title("Effect of Feature Selection on F1-Score")
plt.xlabel("Number of Features")
plt.ylabel("F1-Score")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    results_path / "feature_selection_comparison.png",
    dpi=300
)

plt.close()

print("\nFeature selection experiments completed!")