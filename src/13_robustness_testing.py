from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_path = Path(__file__).resolve().parents[1]

results_path = project_path / "results" / "robustness"
results_path.mkdir(parents=True, exist_ok=True)

# Load selected model configuration
with open(
    project_path / "results" / "threshold" / "selected_model.json",
    encoding="utf-8"
) as file:

    config = json.load(file)

threshold = config["threshold"]
fp_cost = config["false_positive_cost"]
fn_cost = config["false_negative_cost"]

selected_model = joblib.load(
    project_path / "models" / config["model_file"]
)

# ==========================================
# 2. LOAD TRAINING DATA
# ==========================================

df = pd.read_csv(project_path / "data" / "train.csv")

X = df.drop(columns=["class"])
y = df["class"]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scenarios = [
    "Clean",
    "Missing 10%",
    "Missing 20%",
    "Noise 10% IQR",
    "Noise 25% IQR",
    "Positive Shift",
    "Negative Shift"
]

# Store out-of-fold scores
scenario_scores = {
    name: np.zeros(len(X))
    for name in scenarios
}

# ==========================================
# 3. ROBUSTNESS EXPERIMENTS
# ==========================================

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y), start=1
):

    print(f"Running fold {fold}/5...")

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_val = X.iloc[val_idx].copy()

    # Train using the original training fold
    model = clone(selected_model)
    model.fit(X_train, y_train)

    # Calculate IQR using training data only
    spread = (
        X_train.quantile(0.75)
        - X_train.quantile(0.25)
    ).fillna(0)

    # Reproducible corruption
    rng = np.random.default_rng(42 + fold)

    random_mask = rng.random(X_val.shape)
    random_noise = rng.normal(size=X_val.shape)

    # Create corrupted copies
    datasets = {

        "Clean": X_val.copy(),

        "Missing 10%": X_val.mask(
            random_mask < 0.10
        ),

        "Missing 20%": X_val.mask(
            random_mask < 0.20
        ),

        "Noise 10% IQR": (
            X_val + random_noise * 0.10 * spread.to_numpy()
        ),

        "Noise 25% IQR": (
            X_val + random_noise * 0.25 * spread.to_numpy()
        ),

        "Positive Shift": X_val + 0.25 * spread,

        "Negative Shift": X_val - 0.25 * spread
    }

    # Evaluate every scenario using the same model
    for name, data in datasets.items():

        scores = model.predict_proba(data)[:, 1]

        scenario_scores[name][val_idx] = scores

# ==========================================
# 4. EVALUATE PERFORMANCE
# ==========================================

summary = []

actual = y.to_numpy()

clean_predictions = (
    scenario_scores["Clean"] >= threshold
).astype(int)

for name, scores in scenario_scores.items():

    predictions = (
        scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    # Companies correctly detected in clean data
    # but missed after corruption
    new_fn = np.sum(
        (actual == 1)
        & (clean_predictions == 1)
        & (predictions == 0)
    )

    summary.append({
        "Scenario": name,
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
        "ROC-AUC": roc_auc_score(y, scores),
        "FP": fp,
        "FN": fn,
        "Newly Missed Bankruptcies": new_fn,
        "Cost": fp_cost * fp + fn_cost * fn
    })

# ==========================================
# 5. SAVE RESULTS
# ==========================================

summary_df = pd.DataFrame(summary)

clean_f1 = summary_df.iloc[0]["F1"]

summary_df["F1 Change"] = (
    summary_df["F1"] - clean_f1
)

summary_df.to_csv(
    results_path / "robustness_summary.csv",
    index=False
)

print("\n========== ROBUSTNESS RESULTS ==========")

print(
    summary_df[
        ["Scenario", "Accuracy", "Precision",
         "Recall", "F1", "ROC-AUC", "FP", "FN",
         "Cost", "F1 Change"]
    ].to_string(index=False)
)

# ==========================================
# 6. VISUALIZATION
# ==========================================

summary_df.set_index("Scenario")[
    ["Recall", "F1", "ROC-AUC"]
].plot(
    kind="bar",
    figsize=(13, 7),
    rot=20
)

plt.title("Model Robustness Under Data Corruption")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    results_path / "robustness_comparison.png",
    dpi=300
)

plt.close()

# Error cost visualization
summary_df.set_index("Scenario")["Cost"].plot(
    kind="bar",
    figsize=(12, 6),
    color="#2563eb",
    rot=20
)

plt.title("Error Cost Under Data Corruption")
plt.ylabel("Total Error Cost")
plt.tight_layout()

plt.savefig(
    results_path / "robustness_cost.png",
    dpi=300
)

plt.close()

print("\nRobustness testing completed successfully!")