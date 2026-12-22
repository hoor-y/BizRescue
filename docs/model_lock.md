# Final Model Selection

Selected model: Random Forest
Number of features: 64
Number of trees: 100
Maximum depth: 16
Minimum samples per leaf: 1
Class weight: None
Decision threshold: 0.18
Random seed: 42

## Cost Assumptions

False positive cost: 1
False negative cost: 5

## Development Results

Validation cost: 873
Baseline cost: 1630
Recall: 0.702454
F1-score: 0.485684

## Evaluation Protocol

The model and decision threshold were selected using
development data and stratified cross-validation.

The independent test set was not used for model
selection, hyperparameter tuning, or threshold optimization.

The selected model and threshold will remain fixed
during final testing.