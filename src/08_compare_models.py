from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from preprocessing import create_preprocessor

# ==========================================
# 1. LOAD TRAINING DATA
# ==========================================

project_path = Path(__file__).resolve().parents[1]

results_path = project_path / "results" / "model_comparison"
results_path.mkdir(parents=True, exist_ok=True)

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
    "roc_auc": "roc_auc"
}

# ==========================================
# 3. DEFINE CLASSIFIERS
# ==========================================

models = {
    "KNN": (
        KNeighborsClassifier(n_neighbors=5),
        "robust"
    ),

    "Naive Bayes": (
        GaussianNB(),
        "standard"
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
    ),

    "Logistic Regression": (
        LogisticRegression(
            max_iter=3000,
            random_state=42
        ),
        "standard"
    ),

    "SVM": (
        SVC(kernel="rbf", C=1.0),
        "standard"
    )
}

# ==========================================
# 4. BASELINE RESULTS
# ==========================================

summary = []

baseline_scores = pd.read_csv(
    project_path / "results" / "baseline" / "cv_results.csv"
)

baseline_row = {"Model": "Baseline"}

for metric in scoring:

    baseline_row[metric] = (
        baseline_scores[f"test_{metric}"].mean()
    )

    baseline_row[f"{metric}_std"] = (
        baseline_scores[f"test_{metric}"].std(ddof=0)
    )

    baseline_row[f"train_{metric}"] = (
        baseline_scores[f"train_{metric}"].mean()
    )

summary.append(baseline_row)

# ==========================================
# 5. TRAIN AND EVALUATE MODELS
# ==========================================

for name, (classifier, scaling) in models.items():

    print(f"\n========== {name} ==========")

    model = Pipeline([
        ("preprocessing", create_preprocessor(scaling)),
        ("classifier", classifier)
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
        std_score = scores[f"test_{metric}"].std()
        train_score = scores[f"train_{metric}"].mean()

        row[metric] = mean_score
        row[f"{metric}_std"] = std_score
        row[f"train_{metric}"] = train_score

        print(f"{metric}: {mean_score:.4f}")

    summary.append(row)

    filename = name.lower().replace(" ", "_")

    # Save fold results
    pd.DataFrame(scores).to_csv(
        results_path / f"{filename}_cv_results.csv",
        index=False
    )

    # Out-of-fold predictions
    predictions = cross_val_predict(
        model,
        X,
        y,
        cv=cv
    )

    # Confusion matrix
    cm = confusion_matrix(
        y, predictions, labels=[0, 1]
    )

    print("Confusion Matrix:")
    print(cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Non-Bankrupt", "Bankrupt"]
    )

    display.plot(cmap="Blues")

    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        results_path / f"{filename}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

# ==========================================
# 6. OVERALL MODEL COMPARISON
# ==========================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    results_path / "model_summary.csv",
    index=False
)

print("\n========== FINAL MODEL COMPARISON ==========")

print(
    summary_df[
        ["Model", "accuracy", "precision",
         "recall", "f1", "roc_auc"]
    ].to_string(index=False)
)

# Comparison chart
summary_df.set_index("Model")[
    ["precision", "recall", "f1", "roc_auc"]
].plot(
    kind="bar",
    figsize=(14, 7),
    rot=20
)

plt.title("Machine Learning Models Performance")
plt.ylabel("Cross-Validation Score")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    results_path / "model_comparison.png",
    dpi=300
)

plt.close()

print("\nModel comparison completed successfully!")