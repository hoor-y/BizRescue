# BizRescue — Experiment Log

## 1. Experimental Protocol

Random seed: 42

Holdout split:
- Training and development: 80%
- Independent testing: 20%

Development evaluation:
- Five-fold stratified cross-validation
- Preprocessing fitted within training folds
- Feature selection performed within training folds

The independent test set was reserved for final evaluation.

## 2. Experiment Records

### E01 — Dataset Inspection and Cleaning

Objective:
Investigate data quality and class imbalance.

Results:
- Original records: 5910
- Financial features: 64
- Missing values: 4666
- Duplicate records: 60
- Unique records: 5850

Decision:
Remove exact duplicate records and preserve the original
dataset separately.

The minority class requires evaluation metrics beyond
accuracy.

### E02 — Missing Values and Outliers

Objective:
Investigate missing values and extreme financial ratios.

Observations:
- Attr37 contained 2000 missing values in the training set.
- Several financial attributes contained substantial
  numbers of IQR-identified outliers.

Decision:
Use median imputation for missing values.
Do not automatically delete extreme observations,
because financial distress may produce unusual ratios.

The preprocessing pipeline is fitted using training data.

### E03 — Baseline Evaluation

Objective:
Establish a minimum performance reference.

Results:
- Accuracy: 0.9303
- Recall: 0.0000
- F1-score: 0.0000
- ROC-AUC: 0.5000

Interpretation:
Predicting the majority class produces apparently high
accuracy but fails to identify bankrupt companies.

Decision:
Use precision, recall, F1-score, ROC-AUC and error cost
for model evaluation.

### E04 — Feature Scaling

Objective:
Investigate the effect of scaling on KNN.

| Scaling Method | F1-score | ROC-AUC |
|---|---:|---:|
| Unscaled | 0.1956 | 0.6904 |
| StandardScaler | 0.1658 | 0.7033 |
| RobustScaler | 0.2210 | 0.6998 |

Unsuccessful trial:
StandardScaler reduced F1-score compared with the
unscaled model, despite improving ROC-AUC.

Decision:
Use RobustScaler for subsequent KNN experiments based
on its stronger F1-score in this comparison.

### E05 — KNN From Scratch

Objective:
Verify the correctness of the NumPy KNN implementation.

Results:
- Prediction agreement: 100%
- Different predictions: 0
- Matching scores: True

Decision:
The implementation passed verification on the selected
validation split against scikit-learn KNN.

This agreement does not establish equivalence for every
possible dataset or configuration.

### E06 — Initial Model Comparison

Objective:
Compare six machine learning classifiers.

| Model | Accuracy | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| KNN | 0.9306 | 0.1441 | 0.2210 | 0.6998 |
| Naive Bayes | 0.7739 | 0.2981 | 0.1760 | 0.7282 |
| Decision Tree | 0.9252 | 0.4538 | 0.4542 | 0.7071 |
| Random Forest | 0.9376 | 0.2391 | 0.3467 | 0.8917 |
| Logistic Regression | 0.9314 | 0.1228 | 0.1935 | 0.7996 |
| SVM | 0.9308 | 0.0153 | 0.0295 | 0.7741 |

Unsuccessful trials:
Naive Bayes produced weak F1-score and relatively
low accuracy.

SVM showed very poor minority-class recall at its
initial decision settings.

Decision:
Random Forest demonstrated the strongest ranking
performance, while Decision Tree achieved the
highest initial F1-score.

Further optimization was required.

### E07 — Feature Selection

Objective:
Compare 64, 20 and 10 features using ANOVA SelectKBest.

| Model | 64 Features F1 | 20 Features F1 | 10 Features F1 |
|---|---:|---:|---:|
| KNN | 0.2210 | 0.2637 | 0.2663 |
| Decision Tree | 0.4542 | 0.3209 | 0.3063 |
| Random Forest | 0.3467 | 0.3352 | 0.3457 |

Unsuccessful trials:
Reducing the number of features weakened Decision Tree
performance.

Random Forest ROC-AUC decreased after feature reduction.

Decision:
Use 10 selected features for subsequent KNN experiments.
Retain all 64 features for Decision Tree and Random Forest.

### E08 — Model Complexity

Objective:
Investigate underfitting and overfitting.

Decision Tree:
- Depth 1: training and validation F1-score were both zero.
- Unlimited depth: training F1 = 1.0000.
- Unlimited depth: validation F1 = 0.4542.

KNN:
- K = 1: training F1 = 1.0000.
- K = 1: validation F1 = 0.2720.
- K = 101: validation F1 = 0.0180.
- K = 101: validation ROC-AUC = 0.8194.

Interpretation:
Highly complex settings produced large generalization gaps.

A large K reduced minority-class predictions at the default
threshold, even while ranking performance improved.

Decision:
Investigate suitable complexity through cross-validation
and evaluate decision thresholds separately.

### E09 — Hyperparameter Optimization

Objective:
Optimize four candidate models using GridSearchCV.

Selection metric:
Average Precision.

Best Random Forest parameters:
- Number of trees: 100
- Maximum depth: 16
- Minimum samples per leaf: 1
- Class weight: None

Random Forest results:
- ROC-AUC: 0.8948
- Average Precision: 0.4849
- Training F1-score: 0.9625
- Validation F1-score: 0.3404

Limitation:
A substantial training-validation F1 gap remained.

Decision:
Investigate threshold optimization rather than selecting
the final model using accuracy alone.

### E10 — Decision Threshold and Cost Optimization

Objective:
Minimize classification error cost on development
out-of-fold predictions.

Cost assumptions:
- False positive: 1 unit
- False negative: 5 units

| Model | Selected Threshold | Total Cost |
|---|---:|---:|
| Random Forest | 0.18 | 873 |
| Decision Tree | 0.27 | 1001 |
| Logistic Regression | 0.62 | 1122 |
| KNN | 0.11 | 1145 |

Majority baseline cost: 1630.

Decision:
Select Random Forest with a decision threshold of 0.18.

The costs are hypothetical relative penalties, not
measured financial losses.

The final model and threshold were locked before
independent test evaluation.

### E11 — Robustness Testing

Objective:
Investigate sensitivity to synthetic data corruption.

| Scenario | Recall | F1-score | Cost |
|---|---:|---:|---:|
| Clean | 0.7025 | 0.4857 | 873 |
| Missing 10% | 0.6779 | 0.4456 | 970 |
| Missing 20% | 0.6871 | 0.4222 | 1021 |
| Noise 10% IQR | 0.7331 | 0.4389 | 959 |
| Noise 25% IQR | 0.8006 | 0.3037 | 1457 |
| Positive Shift | 0.6074 | 0.4263 | 1045 |
| Negative Shift | 0.9172 | 0.2518 | 1885 |

Failure case:
Negative distribution shift produced 1750 false alerts.
Its total error cost exceeded the majority baseline cost.

Decision:
The application must communicate prediction limitations
and require human review.

### E12 — Independent Final Evaluation

Objective:
Evaluate the locked model on 1170 independent records.

| System | Accuracy | Recall | F1-score | Cost |
|---|---:|---:|---:|---:|
| Baseline | 0.9299 | 0.0000 | 0.0000 | 410 |
| Random Forest 0.50 | 0.9402 | 0.3171 | 0.4262 | 294 |
| Random Forest 0.18 | 0.9026 | 0.7195 | 0.5086 | 206 |

Final Random Forest ROC-AUC: 0.9149.
Final Average Precision: 0.5314.

Selected threshold confusion matrix:

- True Negatives: 997
- False Positives: 91
- False Negatives: 23
- True Positives: 59

Cost reduction versus baseline: 49.76%.

Decision:
Retain the preselected Random Forest model and threshold.
No model selection was performed using the test results.

### E13 — Application Verification

Objective:
Verify the functional Streamlit application and backend.

Observed demonstration results:
- Class 0 example score: 0.0791
- Class 1 example score: 0.8100
- Empty input rejected
- Batch CSV prediction displayed successfully

Automated test results:
- Tests executed: 12
- Tests passed: 12
- Tests failed: 0
- Execution time: 3.290 seconds

The application reproduced the saved independent test
predictions.

### E14 — Post-hoc Error Analysis

Objective:
Investigate the failure cases of the final selected model.

Observed results:
- False negatives: 23
- False positives: 91
- False negatives near the threshold: 3
- False positives near the threshold: 14

Conclusion:
Many classification errors occurred away from the
decision threshold. Missing values alone could not
explain the observed failures.

The selected model and threshold remained unchanged.

## 3. Engineering Limitations

- Historical Polish company data may not generalize to
  other countries or economic environments.
- Company identifiers and timestamps are unavailable for
  reliable group-based or temporal evaluation.
- Development cross-validation was used repeatedly for
  configuration selection, so its estimates may be optimistic.
- Random Forest exhibited a training-validation F1 gap.
- Distribution shift can substantially increase error cost.
- Prediction scores are not calibrated probabilities.
- The cost assumptions are hypothetical.
- The system supports, rather than replaces, human review.

## 4. Final Engineering Decision

Intended user:
A financial analyst or corporate risk assessment officer.

Selected system:
Random Forest with 64 financial features and a fixed
decision threshold of 0.18.

The system flags companies for further review and
prioritizes the detection of possible bankruptcies
while accounting for false alert costs.