from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler


def create_preprocessor(scaling="standard"):

    steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scaling == "standard":
        steps.append(("scaler", StandardScaler()))

    elif scaling == "robust":
        steps.append(("scaler", RobustScaler()))

    elif scaling != "none":
        raise ValueError("Invalid scaling method")

    return Pipeline(steps)