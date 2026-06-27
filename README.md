# Credit Risk Analytics & Loan Default Prediction

Predicts loan default risk using a LendingClub-style loan dataset (105K+ records), with a full pipeline from raw data through SQL-based extraction, automated data validation, and model training.

## Results

| Model | AUC-ROC |
|---|---|
| Logistic Regression | 0.869 |
| Random Forest | 0.862 |
| **XGBoost** | **0.876** |

![Model Performance](model_performance.png)

## Pipeline

```
01_generate_data.py        -> generates a realistic loan dataset (LendingClub-style schema)
00_sql_extraction.py       -> loads data into SQLite, filters via SQL, runs GROUP BY sanity checks
02_data_validation.py      -> automated validation: missing values, duplicates, impossible values,
                               statistical outliers (IQR), cross-field consistency checks
03_train_models.py         -> feature engineering + trains Logistic Regression, Random Forest, XGBoost
04_visualize.py             -> generates ROC curve comparison and feature importance charts
```

## Key features engineered

- `credit_util_x_dti` — interaction between revolving utilization and debt-to-income ratio
- `income_to_loan_ratio` — annual income relative to loan amount
- `acc_utilization_ratio` — ratio of open to total credit accounts

## Data validation

Before modeling, every record passes through automated checks for:
- Missing critical fields
- Exact duplicate records
- Logically impossible values (negative DTI, negative income)
- Statistical outliers (IQR method, 3x multiplier to avoid over-flagging skewed income data)
- Cross-field consistency (installment amount vs. amortization formula)

~8.7% of raw records are flagged; flagged-but-recoverable records are imputed, untrustworthy records are dropped.

## SQL layer

Raw data is loaded into a local SQLite database. SQL handles filtering to complete/resolved records and a sanity-check aggregation (default rate by loan grade), before handing off to Python for deeper validation and modeling.

## Tech stack

Python, pandas, scikit-learn, XGBoost, SQLite, matplotlib

## Setup

```bash
pip install -r requirements.txt
python 01_generate_data.py
python 00_sql_extraction.py
python 02_data_validation.py
python 03_train_models.py
python 04_visualize.py
```

## Note on data

This project uses a synthetically generated dataset built to match the schema and statistical relationships of the public LendingClub Loan dataset (Kaggle), since the full original dataset is several GB. Risk relationships (DTI, utilization, delinquency history, loan grade, etc.) are deliberately encoded so models learn genuine, realistic patterns rather than noise.
