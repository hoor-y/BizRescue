from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve
)

# ==================== PATHS ====================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results" / "final_test"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ==================== LOAD SELECTED MODEL ====================

config_path = (
    ROOT / "results" / "threshold" / "selected_model.json"
)

with open(config_path, "r", encoding="utf-8") as file:
    config = json.load(file)

model = joblib.load(
    MODELS_DIR / config["model_file"]
)

threshold = float(config["threshold"])

fp_cost = config["false_positive_cost"]
fn_cost = config["false_negative_cost"]

# Confirm the locked decision settings
if (
    config["model"] != "Random Forest"
    or threshold != 0.18
    or fp_cost != 1
    or fn_cost != 5
):
    raise ValueError("Locked model settings have changed.")

# ==================== LOAD INDEPENDENT TEST DATA ====================

test_df = pd.read_csv(DATA_DIR / "test.csv")

feature_columns = [
    f"Attr{i}" for i in range(1, 65)
]

X_test = test_df[feature_columns]
y_test = test_df["class"].astype(int).to_numpy()

if len(test_df) != 1170:
    raise ValueError("Unexpected test set size.")

if np.sum(y_test == 1) != 82:
    raise ValueError("Unexpected test class distribution.")

print("========== INDEPENDENT TEST SET ==========")
print("Number of records:", len(test_df))
print("Number of features:", X_test.shape[1])
print("Non-bankrupt:", np.sum(y_test == 0))
print("Bankrupt:", np.sum(y_test == 1))

# ==================== GENERATE PREDICTIONS ====================

# The model is already trained.
# No fitting or tuning is performed here.

positive_index = list(model.classes_).index(1)

risk_scores = model.predict_proba(X_test)[:, positive_index]

# Majority-class baseline
baseline_predictions = np.zeros(len(y_test), dtype=int)
baseline_scores = np.zeros(len(y_test))

# Conventional threshold
default_predictions = (risk_scores >= 0.50).astype(int)

# Locked optimized threshold
selected_predictions = (
    risk_scores >= threshold
).astype(int)

# ==================== EVALUATION FUNCTION ====================

def evaluate(name, predictions, scores):

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = fp * fp_cost + fn * fn_cost

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, scores),
        "Average Precision": average_precision_score(
            y_test, scores
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Cost": total_cost
    }

# ==================== EVALUATE ALL THREE CASES ====================

results = [
    evaluate(
        "Baseline",
        baseline_predictions,
        baseline_scores
    ),
    evaluate(
        "Random Forest - 0.50",
        default_predictions,
        risk_scores
    ),
    evaluate(
        f"Random Forest - {threshold:.2f}",
        selected_predictions,
        risk_scores
    )
]

summary = pd.DataFrame(results)

summary.to_csv(
    RESULTS_DIR / "final_metrics.csv",
    index=False
)

print("\n========== FINAL TEST RESULTS ==========")

print(
    summary.round(4).to_string(index=False)
)

# ==================== COST REDUCTION ====================

baseline_cost = results[0]["Cost"]
default_cost = results[1]["Cost"]
selected_cost = results[2]["Cost"]

cost_reduction = (
    (baseline_cost - selected_cost) / baseline_cost
) * 100

print("\n========== COST ANALYSIS ==========")

print("Baseline cost:", baseline_cost)
print("Default threshold cost:", default_cost)
print("Selected threshold cost:", selected_cost)

print(
    f"Cost reduction versus baseline: "
    f"{cost_reduction:.2f}%"
)

# ==================== CONFUSION MATRICES ====================

fig, axes = plt.subplots(
    1, 3, figsize=(17, 5)
)

cases = [
    ("Baseline", baseline_predictions),
    ("Random Forest - 0.50", default_predictions),
    (
        f"Random Forest - {threshold:.2f}",
        selected_predictions
    )
]

for ax, (name, predictions) in zip(axes, cases):

    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Non-Bankrupt", "Bankrupt"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d"
    )

    ax.set_title(name)

fig.suptitle("Final Test Confusion Matrices")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==================== ROC AND PR CURVES ====================

fpr, tpr, _ = roc_curve(y_test, risk_scores)

precision, recall, _ = precision_recall_curve(
    y_test, risk_scores
)

auc_score = roc_auc_score(y_test, risk_scores)

ap_score = average_precision_score(
    y_test, risk_scores
)

fig, axes = plt.subplots(
    1, 2, figsize=(13, 5)
)

# ROC Curve
axes[0].plot(
    fpr, tpr,
    label=f"Random Forest (AUC = {auc_score:.4f})"
)

axes[0].plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="gray",
    label="Random Baseline"
)

axes[0].set_title("ROC Curve")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()
axes[0].grid(alpha=0.3)

# Precision-Recall Curve
axes[1].plot(
    recall, precision,
    label=f"Random Forest (AP = {ap_score:.4f})"
)

axes[1].axhline(
    y=y_test.mean(),
    linestyle="--",
    color="gray",
    label="Positive Class Prevalence"
)

axes[1].set_title("Precision-Recall Curve")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "roc_pr_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==================== COST COMPARISON PLOT ====================

plt.figure(figsize=(10, 6))

bars = plt.bar(
    ["Baseline", "Threshold 0.50", f"Threshold {threshold:.2f}"],
    [baseline_cost, default_cost, selected_cost],
    color=["gray", "royalblue", "seagreen"]
)

plt.bar_label(bars, padding=3)

plt.ylabel("Total Error Cost")
plt.title("Final Test: Error Cost Comparison")
plt.ylim(
    0, max(baseline_cost, default_cost, selected_cost) * 1.15
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "cost_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==================== SAVE INDIVIDUAL PREDICTIONS ====================

predictions_df = pd.DataFrame({
    "Test_Row": np.arange(len(y_test)),
    "Actual_Class": y_test,
    "Risk_Score": risk_scores,
    "Prediction_0.50": default_predictions,
    "Selected_Prediction": selected_predictions
})

predictions_df["Error_Type"] = np.select(
    [
        (y_test == 1) & (selected_predictions == 0),
        (y_test == 0) & (selected_predictions == 1),
        (y_test == 1) & (selected_predictions == 1)
    ],
    [
        "False Negative",
        "False Positive",
        "True Positive"
    ],
    default="True Negative"
)

predictions_df.to_csv(
    RESULTS_DIR / "test_predictions.csv",
    index=False
)

# Save misclassified records for failure analysis

error_mask = y_test != selected_predictions

error_cases = pd.concat(
    [predictions_df, X_test],
    axis=1
).loc[error_mask]

error_cases.to_csv(
    RESULTS_DIR / "error_cases.csv",
    index=False
)

print("\n========== SELECTED MODEL ERRORS ==========")

print(
    predictions_df["Error_Type"].value_counts()
)

print("\nFinal evaluation completed successfully!")
print("Results saved in:", RESULTS_DIR)