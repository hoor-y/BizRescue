# BizRescue Data Dictionary

## Dataset Source

Dataset: Polish Companies Bankruptcy
Repository: UCI Machine Learning Repository
Dataset creator: Sebastian Tomczak
Publication year: 2016
DOI: https://doi.org/10.24432/C5F600
License: Creative Commons Attribution 4.0 International (CC BY 4.0)

Selected file: 5year.arff
Prediction horizon: One year
Original records: 5910
Unique records after duplicate removal: 5850
Financial features: 64
Target variable: class

## Target Variable

- 0: Non-bankrupt
- 1: Bankrupt

## Financial Abbreviations

| Abbreviation | Definition |
|---|---|
| NP | Net profit |
| GP | Gross profit |
| GP3 | Gross profit over the source-defined three-year period |
| OP | Operating profit |
| SP | Profit on sales |
| EBIT | Earnings before interest and taxes |
| RE | Retained earnings |
| TA | Total assets |
| CA | Current assets |
| FA | Fixed assets |
| TL | Total liabilities |
| STL | Short-term liabilities |
| LTL | Long-term liabilities |
| CL | Current liabilities |
| WC | Working capital |
| E | Equity |
| BE | Book value of equity |
| SC | Share capital |
| CC | Permanent or constant capital |
| S | Sales |
| TS | Total sales |
| INV | Inventory |
| AR | Accounts receivable |
| STS | Short-term securities |
| Cash | Cash holdings |
| OPEX | Operating expenses |
| COGS | Cost of goods or products sold |
| TC | Total costs |
| DEP | Depreciation |
| INT | Interest |
| FE | Financial expenses |
| EI | Extraordinary items |
| RD | Receivables turnover in days |
| ID | Inventory turnover in days |

## Feature Documentation

The complete feature dictionary is provided in
feature_dictionary.csv.

Financial feature names and categories have been organized
for usability in the BizRescue application.

The mathematical definitions are adapted from the original
UCI dataset documentation.

## Important Notes

- The input values must follow the original dataset definitions.
- Ratio values must not be converted into percentages before prediction.
- Missing values are handled by the trained preprocessing pipeline.
- The source-defined formulas for Attr48 and Attr49 are
  preserved rather than replaced with standard EBITDA formulas.
- The source does not specify the logarithm base for Attr29.
- The original dataset does not contain company identifiers.
- Model predictions support financial review and do not
  constitute definitive bankruptcy determinations.