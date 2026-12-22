"""Post-hoc analysis of saved holdout predictions. No model fitting or tuning."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final_test"
config = json.loads((ROOT / "results" / "threshold" / "selected_model.json").read_text())
threshold = float(config["threshold"])
assert threshold == 0.18, "Expected locked threshold 0.18"
test = pd.read_csv(ROOT / "data" / "test.csv")
pred = pd.read_csv(OUT / "test_predictions.csv").sort_values("Test_Row").reset_index(drop=True)
cols = [f"Attr{i}" for i in range(1, 65)]
assert np.array_equal(pred["Test_Row"], np.arange(len(test)))
assert np.array_equal(pred["Actual_Class"], test["class"])
assert np.array_equal(pred["Selected_Prediction"], (pred["Risk_Score"] >= threshold).astype(int))
expected = np.select(
    [(pred.Actual_Class == 1) & (pred.Selected_Prediction == 0),
     (pred.Actual_Class == 0) & (pred.Selected_Prediction == 1),
     (pred.Actual_Class == 1) & (pred.Selected_Prediction == 1)],
    ["False Negative", "False Positive", "True Positive"], default="True Negative"
)
assert np.array_equal(pred.Error_Type, expected)
pred["Missing_Features"] = test[cols].isna().sum(axis=1)
pred["Within_0.03_of_Threshold"] = (pred.Risk_Score - threshold).abs() <= 0.03
for col in ["Attr1", "Attr2", "Attr4", "Attr23"]:
    pred[col] = test[col]
summary = pred.groupby("Error_Type").agg(
    Count=("Risk_Score", "size"),
    Min_Score=("Risk_Score", "min"),
    Median_Score=("Risk_Score", "median"),
    Max_Score=("Risk_Score", "max"),
    Mean_Missing=("Missing_Features", "mean"),
    Median_Missing=("Missing_Features", "median"),
    Any_Missing=("Missing_Features", lambda s: (s > 0).sum()),
    High_Missingness=("Missing_Features", lambda s: (s / len(cols) > 0.20).sum()),
    Near_Threshold=("Within_0.03_of_Threshold", "sum"),
    Median_Attr1=("Attr1", "median"),
    Median_Attr2=("Attr2", "median"),
    Median_Attr4=("Attr4", "median"),
    Median_Attr23=("Attr23", "median")
).reset_index()
rows = []
for kind, ascending in [("False Negative", True), ("False Positive", False)]:
    errors = pred[pred.Error_Type == kind].sort_values(["Risk_Score", "Test_Row"], ascending=[ascending, True])
    if not errors.empty:
        for label, row in [("Most extreme score", errors.iloc[0]), ("Closest to threshold", errors.iloc[-1])]:
            rows.append({"Case": label, **row.to_dict()})
cases = pd.DataFrame(rows)
summary.to_csv(OUT / "error_analysis_summary.csv", index=False)
cases.to_csv(OUT / "representative_errors.csv", index=False)
print(summary.round(4).to_string(index=False))
print("\nRepresentative errors (zero-based test row identifiers):")
print(cases.round(4).to_string(index=False))
print("\nPost-hoc analysis complete. Model and threshold are unchanged.")
