# BizRescue

## Machine Learning Decision Support System

BizRescue is an academic machine learning application
designed to support corporate bankruptcy risk screening
using financial indicators.

The project combines experimental machine learning,
cost-sensitive decision-making, and an interactive
Streamlit application.

## Dataset

- Dataset: Polish Companies Bankruptcy
- Source: UCI Machine Learning Repository
- DOI: https://doi.org/10.24432/C5F600
- License: CC BY 4.0
- Selected file: 5year.arff
- Original records: 5,910
- Unique records: 5,850
- Financial features: 64
- Training records: 4,680
- Independent testing records: 1,170
- Prediction horizon: One year

## Machine Learning Models

The project evaluates six classifiers:

1. K-Nearest Neighbors (KNN)
2. Gaussian Naive Bayes
3. Decision Tree
4. Random Forest
5. Logistic Regression
6. Support Vector Machine

A majority-class baseline is used as a reference.

KNN was also implemented from scratch using NumPy
and verified against the scikit-learn implementation.

## Experimental Analysis

The project includes:

- Exploratory data analysis
- Missing-value handling
- Outlier analysis
- Feature scaling comparison
- Feature selection experiments
- Stratified cross-validation
- Underfitting and overfitting analysis
- Hyperparameter optimization
- Cost-sensitive threshold optimization
- Robustness testing
- Independent holdout evaluation

## Selected Model

| Parameter | Value |
|---|---|
| Classifier | Random Forest |
| Number of trees | 100 |
| Maximum depth | 16 |
| Minimum samples per leaf | 1 |
| Features | 64 |
| Decision threshold | 0.18 |
| Random seed | 42 |
| False positive cost | 1 |
| False negative cost | 5 |

## Independent Test Results

| Metric | Result |
|---|---:|
| Accuracy | 90.26% |
| Precision | 39.33% |
| Recall | 71.95% |
| F1-score | 50.86% |
| ROC-AUC | 91.49% |
| Average Precision | 53.14% |
| Error Cost | 206 |
| Cost Reduction vs. Baseline | 49.76% |

The selected decision threshold reduces the cost
of classification errors under the assumed cost
scenario, rather than simply maximizing accuracy.

## Application Features

- Model performance dashboard
- Single company risk assessment
- Batch CSV predictions
- Input validation and missingness warnings
- Downloadable prediction results
- Financial feature dictionary
- Experimental results visualization

## Technology Stack

- Python 3.13.3
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Git and GitHub

## Project Structure

```text
BizRescue/
├── .streamlit/
├── data/
├── docs/
├── models/
├── results/
├── src/
├── app.py
├── requirements.txt
└── README.md
```

## Installation

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install project dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Model Artifacts

Serialized model files are excluded from Git tracking.

The final submission should include the trained
Random Forest model:

```text
models/random_forest_tuned.joblib
```

If the trained model is unavailable, regenerate
the tuned models using the training dataset:

```powershell
python src/11_hyperparameter_tuning.py
```

The selected model configuration is stored in:

```text
results/threshold/selected_model.json
```

Model selection and the decision threshold must
remain fixed during final evaluation.

## Running the Application

```powershell
python -m streamlit run app.py
```

Open:

http://localhost:8501

## Application Testing

The project includes 12 automated backend tests.

Run:

```powershell
python src/15_application_tests.py
```

All 12 tests passed during the recorded application test run.

The tests cover input validation, feature ordering,
single and batch prediction consistency, missing data,
decision threshold consistency, and reproduction
of saved final test predictions.

## Reproducing the Experiments

Run the numbered experiment scripts in order,
starting with:

```text
src/01_inspect_data.py
```

and ending with:

```text
src/16_error_analysis.py
The final error analysis is performed after independent test evaluation, without modifying the selected model or decision threshold.
```

The original dataset and experimental results
are included in the repository.

The holdout test set must not be used for
model selection or parameter optimization.

## Limitations

- The dataset represents historical Polish companies.
- The dataset does not provide company identifiers.
- The dataset has substantial class imbalance.
- Model performance can decline under distribution shifts.
- Risk scores are not calibrated bankruptcy probabilities.
- The assumed classification costs are hypothetical.
- Predictions require human financial review.

## Academic Purpose

This project was developed for the Data Mining and
Machine Learning course at An-Najah National University.

BizRescue is an academic decision-support prototype,
not a definitive bankruptcy determination system.