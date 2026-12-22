from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FEATURES = [f"Attr{i}" for i in range(1, 65)]


def load_model():

    config_path = (
        ROOT / "results" / "threshold" / "selected_model.json"
    )

    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)

    if (
        config["model"] != "Random Forest"
        or float(config["threshold"]) != 0.18
    ):
        raise ValueError("The locked model settings have changed.")

    model_path = ROOT / "models" / config["model_file"]

    model = joblib.load(model_path)

    expected_features = list(
        getattr(model, "feature_names_in_", FEATURES)
    )

    if expected_features != FEATURES:
        raise ValueError("Unexpected model feature order.")

    return model, config


def validate_input(data):

    if data.empty:
        raise ValueError("No company records were provided.")

    if not data.columns.is_unique:
        raise ValueError("Duplicate column names are not allowed.")

    missing_columns = [
        col for col in FEATURES
        if col not in data.columns
    ]

    extra_columns = [
        col for col in data.columns
        if col not in FEATURES
    ]

    if missing_columns:
        raise ValueError(
            "Missing columns: " + ", ".join(missing_columns)
        )

    if extra_columns:
        raise ValueError(
            "Unexpected columns: " + ", ".join(extra_columns)
        )

    X = data[FEATURES].copy().reset_index(drop=True)

    # Accept empty values and question marks as missing values.
    X = X.replace(
        r"^\s*(?:\?)?\s*$",
        np.nan,
        regex=True
    )

    numeric_X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    invalid = X.notna() & numeric_X.isna()

    if invalid.any().any():

        row, col = np.argwhere(
            invalid.to_numpy()
        )[0]

        raise ValueError(
            f"Invalid numeric value in record "
            f"{row + 1}, feature {FEATURES[col]}."
        )

    numeric_X = numeric_X.astype(float)

    if np.isinf(numeric_X.to_numpy()).any():
        raise ValueError("Infinite values are not allowed.")

    if numeric_X.isna().all(axis=1).any():
        raise ValueError(
            "A company cannot have all 64 features missing."
        )

    return numeric_X


def predict_companies(data, model, config):

    X = validate_input(data)

    threshold = float(config["threshold"])

    positive_index = list(model.classes_).index(1)

    # Preprocessing is automatically applied
    # by the saved trained pipeline.

    scores = model.predict_proba(X)[:, positive_index]

    predictions = (scores >= threshold).astype(int)

    missing_counts = X.isna().sum(axis=1)

    results = pd.DataFrame({

        "Record": np.arange(1, len(X) + 1),

        "Risk_Score": scores,

        "Predicted_Class": predictions,

        "Decision": np.where(
            predictions == 1,
            "Review Required",
            "No Alert"
        ),

        "Missing_Features": missing_counts,

        "Missingness_Warning": np.where(
            missing_counts / 64 > 0.20,
            "High missingness",
            "No high-missingness warning"
        )

    })

    return results