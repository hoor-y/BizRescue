from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

# ==========================================
# 1. PATHS AND DATA
# ==========================================

project_path = Path(__file__).resolve().parents[1]

results_path = project_path / "results" / "threshold"
results_path.mkdir(parents=True, exist_ok=True)

models_path = project_path / "models"

df = pd.read_csv(project_path / "data" / "train.csv")

X = df.drop(columns=["class"])
y = df["class"]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

models = {
    "Decision Tree": "decision_tree_tuned.joblib",
    "Random Forest": "random_forest_tuned.joblib",
    "KNN": "knn_tuned.joblib",
    "Logistic Regression": "logistic_regression_tuned.joblib"
}

thresholds = np.append(
    np.linspace(0, 1, 101),
    1.01
)

all_results = []

oof_data = pd.DataFrame({
    "Actual": y.to_numpy()
})

# ==========================================
# 2. THRESHOLD EXPERIMENT
# ==========================================

for name, filename in models.items():

    print(f"\nProcessing {name}...")

    model = joblib.load(models_path / filename)

    # Out-of-fold prediction scores
    scores = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
        method="predict_proba"
    )[:, 1]

    oof_data[name] = scores

    auc = roc_auc_score(y, scores)
    ap = average_precision_score(y, scores)

    for threshold in thresholds:

        predictions = (
            scores >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y,
            predictions,
            labels=[0, 1]
        ).ravel()

        all_results.append({
            "Model": name,
            "Threshold": threshold,
            "Accuracy": accuracy_score(y, predictions),
            "Precision": precision_score(
                y, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y, predictions, zero_division=0
            ),
            "F1": f1_score(
                y, predictions, zero_division=0
            ),
            "ROC-AUC": auc,
            "Average Precision": ap,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Cost_FN1": fp + fn,
            "Cost_FN5": fp + 5 * fn,
            "Cost_FN10": fp + 10 * fn
        })

# Save all threshold results
results_df = pd.DataFrame(all_results)

results_df.to_csv(
    results_path / "threshold_results.csv",
    index=False
)

oof_data.to_csv(
    results_path / "oof_scores.csv",
    index=False
)

# ==========================================
# 3. BEST THRESHOLD FOR EACH MODEL
# ==========================================

best_rows = []

for ratio in [1, 5, 10]:

    cost_column = f"Cost_FN{ratio}"

    for name in models:

        model_results = results_df[
            results_df["Model"] == name
        ]

        best = model_results.sort_values(
            by=[cost_column, "Recall", "Threshold"],
            ascending=[True, False, False]
        ).iloc[0]

        row = best.to_dict()

        row["FN Cost"] = ratio
        row["Total Cost"] = best[cost_column]

        best_rows.append(row)

summary_df = pd.DataFrame(best_rows)

summary_df.to_csv(
    results_path / "threshold_summary.csv",
    index=False
)

# ==========================================
# 4. SELECT MODEL USING PRIMARY COST
# ==========================================

primary_results = summary_df[
    summary_df["FN Cost"] == 5
].sort_values(
    by=["Total Cost", "Recall", "Average Precision"],
    ascending=[True, False, False]
)

print("\n========== PRIMARY COST SCENARIO ==========")

print(
    primary_results[
        ["Model", "Threshold", "Precision",
         "Recall", "F1", "FP", "FN", "Total Cost"]
    ].to_string(index=False)
)

# Majority-class baseline cost
baseline_cost = 5 * int((y == 1).sum())

print("\nBaseline Cost:", baseline_cost)

# Best model under the primary scenario
best_model = primary_results.iloc[0]

selection = {
    "model": best_model["Model"],
    "model_file": models[best_model["Model"]],
    "threshold": float(best_model["Threshold"]),
    "false_positive_cost": 1,
    "false_negative_cost": 5,
    "validation_cost": int(best_model["Total Cost"])
}

with open(
    results_path / "selected_model.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(selection, file, indent=4)

print("\n========== SELECTED MODEL ==========")
print(json.dumps(selection, indent=4))

# ==========================================
# 5. COST COMPARISON PLOT
# ==========================================

plt.figure(figsize=(11, 6))

for name in models:

    subset = results_df[
        results_df["Model"] == name
    ]

    plt.plot(
        subset["Threshold"],
        subset["Cost_FN5"],
        label=name
    )

plt.axvline(
    x=0.5,
    color="black",
    linestyle="--",
    label="Reference Threshold"
)

plt.xlabel("Decision Threshold")
plt.ylabel("Total Error Cost")
plt.title("Decision Threshold vs. Error Cost")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    results_path / "cost_comparison.png",
    dpi=300
)

plt.close()

print("\nThreshold experiment completed successfully!")