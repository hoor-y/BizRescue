from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import create_preprocessor

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_path = Path(__file__).resolve().parents[1]

results_path = project_path / "results" / "tuning"
models_path = project_path / "models"

results_path.mkdir(parents=True, exist_ok=True)
models_path.mkdir(parents=True, exist_ok=True)

# Load training data only
df = pd.read_csv(project_path / "data" / "train.csv")

X = df.drop(columns=["class"])
y = df["class"]

# ==========================================
# 2. CROSS-VALIDATION
# ==========================================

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
    "roc_auc": "roc_auc",
    "average_precision": "average_precision"
}

# ==========================================
# 3. MODELS AND PARAMETER GRIDS
# ==========================================

experiments = {

    "Decision Tree": {

        "model": Pipeline([
            ("preprocessing", create_preprocessor("none")),
            ("classifier", DecisionTreeClassifier(
                random_state=42
            ))
        ]),

        "params": {
            "classifier__max_depth": [3, 5, 8, 12, None],
            "classifier__min_samples_leaf": [1, 5, 10],
            "classifier__class_weight": [None, "balanced"]
        }
    },

    "Random Forest": {

        "model": Pipeline([
            ("preprocessing", create_preprocessor("none")),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            ))
        ]),

        "params": {
            "classifier__max_depth": [8, 16, None],
            "classifier__min_samples_leaf": [1, 5],
            "classifier__class_weight": [
                None, "balanced_subsample"
            ]
        }
    },

    "KNN": {

        "model": Pipeline([
            ("preprocessing", create_preprocessor("robust")),
            ("selector", SelectKBest(f_classif, k=10)),
            ("classifier", KNeighborsClassifier())
        ]),

        "params": {
            "classifier__n_neighbors": [5, 21, 51, 101],
            "classifier__weights": ["uniform", "distance"]
        }
    },

    "Logistic Regression": {

        "model": Pipeline([
            ("preprocessing", create_preprocessor("standard")),
            ("classifier", LogisticRegression(
                max_iter=3000,
                random_state=42
            ))
        ]),

        "params": {
            "classifier__C": [0.1, 1, 10],
            "classifier__class_weight": [None, "balanced"]
        }
    }
}

# ==========================================
# 4. GRID SEARCH
# ==========================================

summary = []

for name, config in experiments.items():

    print(f"\n========== TUNING {name} ==========")

    search = GridSearchCV(
        estimator=config["model"],
        param_grid=config["params"],
        scoring=scoring,
        refit="average_precision",
        cv=cv,
        return_train_score=True,
        n_jobs=1,
        verbose=1,
        error_score="raise"
    )

    search.fit(X, y)

    best_index = search.best_index_

    row = {
        "Model": name,
        "Best Parameters": json.dumps(search.best_params_)
    }

    for metric in scoring:

        row[metric] = search.cv_results_[
            f"mean_test_{metric}"
        ][best_index]

        row[f"{metric}_std"] = search.cv_results_[
            f"std_test_{metric}"
        ][best_index]

    row["train_f1"] = search.cv_results_[
        "mean_train_f1"
    ][best_index]

    row["f1_gap"] = row["train_f1"] - row["f1"]

    summary.append(row)

    print("\nBest Parameters:")
    print(search.best_params_)

    print("\nBest Validation Results:")

    for metric in scoring:
        print(f"{metric}: {row[metric]:.4f}")

    filename = name.lower().replace(" ", "_")

    # Save all tuning trials
    pd.DataFrame(search.cv_results_).to_csv(
        results_path / f"{filename}_grid_results.csv",
        index=False
    )

    # Save tuned pipeline
    joblib.dump(
        search.best_estimator_,
        models_path / f"{filename}_tuned.joblib"
    )

# ==========================================
# 5. FINAL COMPARISON
# ==========================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    results_path / "tuning_summary.csv",
    index=False
)

print("\n========== TUNING SUMMARY ==========")

print(
    summary_df[
        ["Model", "accuracy", "precision", "recall",
         "f1", "roc_auc", "average_precision"]
    ].to_string(index=False)
)

print("\nHyperparameter tuning completed successfully!")