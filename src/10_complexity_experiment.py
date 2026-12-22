from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    make_scorer,
    f1_score,
    recall_score
)

from preprocessing import create_preprocessor

# Project paths
project_path = Path(__file__).resolve().parents[1]

results_path = project_path / "results" / "complexity"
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
    "f1": make_scorer(f1_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "roc_auc": "roc_auc"
}

# Experiment configurations
experiments = {
    "Decision Tree": {
        "values": [1, 2, 3, 5, 8, 12, None],
        "parameter": "max_depth"
    },

    "KNN": {
        "values": [1, 3, 5, 11, 21, 51, 101],
        "parameter": "n_neighbors"
    }
}

all_results = []

# Run complexity experiments
for name, config in experiments.items():

    model_results = []

    for value in config["values"]:

        if name == "Decision Tree":

            model = Pipeline([
                ("preprocessing", create_preprocessor("none")),
                ("classifier", DecisionTreeClassifier(
                    max_depth=value,
                    random_state=42
                ))
            ])

        else:

            model = Pipeline([
                ("preprocessing", create_preprocessor("robust")),
                ("selector", SelectKBest(
                    score_func=f_classif,
                    k=10
                )),
                ("classifier", KNeighborsClassifier(
                    n_neighbors=value
                ))
            ])

        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=scoring,
            return_train_score=True
        )

        row = {
            "Model": name,
            "Parameter": config["parameter"],
            "Value": str(value)
        }

        for metric in scoring:

            row[f"Train_{metric}"] = (
                scores[f"train_{metric}"].mean()
            )

            row[f"Validation_{metric}"] = (
                scores[f"test_{metric}"].mean()
            )

        row["F1_Gap"] = (
            row["Train_f1"] - row["Validation_f1"]
        )

        model_results.append(row)
        all_results.append(row)

        print(f"\n{name} - {config['parameter']} = {value}")

        print(f"Training F1: {row['Train_f1']:.4f}")
        print(f"Validation F1: {row['Validation_f1']:.4f}")
        print(f"F1 Gap: {row['F1_Gap']:.4f}")

    # Save model-specific results
    model_df = pd.DataFrame(model_results)

    filename = name.lower().replace(" ", "_")

    model_df.to_csv(
        results_path / f"{filename}_complexity.csv",
        index=False
    )

    # Plot training vs validation performance
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, metric in zip(axes, ["f1", "roc_auc"]):

        ax.plot(
            model_df["Value"],
            model_df[f"Train_{metric}"],
            marker="o",
            label="Training"
        )

        ax.plot(
            model_df["Value"],
            model_df[f"Validation_{metric}"],
            marker="s",
            label="Validation"
        )

        ax.set_xlabel(config["parameter"])
        ax.set_ylabel(metric.upper())
        ax.set_title(f"{name}: {metric.upper()}")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout()

    plt.savefig(
        results_path / f"{filename}_complexity.png",
        dpi=300
    )

    plt.close()

# Save combined results
summary_df = pd.DataFrame(all_results)

summary_df.to_csv(
    results_path / "complexity_summary.csv",
    index=False
)

print("\n========== COMPLEXITY SUMMARY ==========")

print(
    summary_df[
        ["Model", "Value", "Train_f1",
         "Validation_f1", "F1_Gap", "Validation_roc_auc"]
    ].to_string(index=False)
)

print("\nComplexity experiments completed successfully!")