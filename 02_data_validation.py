"""
Credit Risk Analytics & Loan Default Prediction
Step 2: Automated Data Validation & Anomaly Detection

Implements rule-based + statistical checks to catch:
- Missing/null values
- Duplicate records
- Logically impossible values (negative DTI, etc.)
- Statistical outliers (fat-finger entry errors)
- Cross-field inconsistencies
"""

import pandas as pd
import numpy as np

df = pd.read_csv('/home/claude/credit_risk_project/loan_data_raw.csv')

validation_report = {}
flags = pd.DataFrame(index=df.index)

# ---- Check 1: Missing values ----
missing_counts = df.isnull().sum()
validation_report['missing_values'] = missing_counts[missing_counts > 0].to_dict()
flags['missing_data'] = df.isnull().any(axis=1)

# ---- Check 2: Exact duplicate rows ----
flags['duplicate_record'] = df.duplicated(keep='first')
validation_report['duplicate_records'] = int(flags['duplicate_record'].sum())

# ---- Check 3: Logically impossible values ----
flags['negative_dti'] = df['dti'] < 0
flags['negative_income'] = df['annual_inc'] < 0
flags['invalid_util_pct'] = df['revol_util'] > 100  # >100% utilization is rare/flaggable
validation_report['negative_dti_count'] = int(flags['negative_dti'].sum())
validation_report['negative_income_count'] = int(flags['negative_income'].sum())
validation_report['util_over_100_count'] = int(flags['invalid_util_pct'].sum())

# ---- Check 4: Statistical outliers (IQR method) on key numeric fields ----
def iqr_outlier_flag(series, multiplier=3):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
    return (series < lower) | (series > upper)

for col in ['annual_inc', 'loan_amnt', 'dti']:
    flags[f'{col}_outlier'] = iqr_outlier_flag(df[col].fillna(df[col].median()))
    validation_report[f'{col}_outlier_count'] = int(flags[f'{col}_outlier'].sum())

# ---- Check 5: Cross-field consistency ----
# installment should roughly match an amortization formula given loan_amnt, int_rate, term
expected_installment = (df['loan_amnt'] * (df['int_rate']/1200)) / (1 - (1 + df['int_rate']/1200) ** (-df['term']))
flags['installment_mismatch'] = (np.abs(df['installment'] - expected_installment) / expected_installment) > 0.15
validation_report['installment_mismatch_count'] = int(flags['installment_mismatch'].sum())

# ---- Aggregate: any flag raised ----
flags['any_flag'] = flags.any(axis=1)
validation_report['total_flagged_records'] = int(flags['any_flag'].sum())
validation_report['pct_flagged'] = round(100 * flags['any_flag'].mean(), 2)
validation_report['total_records'] = len(df)

# ---- Save flagged records for review + cleaned dataset for modeling ----
flags.to_csv('/home/claude/credit_risk_project/validation_flags.csv', index=False)

df_clean = df.copy()
df_clean = df_clean[~flags['duplicate_record']]  # drop duplicates
df_clean = df_clean[~flags.loc[~flags['duplicate_record'], 'negative_dti']]  # drop impossible records
df_clean = df_clean[~flags.loc[df_clean.index, 'negative_income']]
df_clean = df_clean[~flags.loc[df_clean.index, 'invalid_util_pct']]
df_clean = df_clean[~flags.loc[df_clean.index, 'installment_mismatch']]

# impute remaining missing values (median for numeric, mode for categorical)
num_cols = df_clean.select_dtypes(include=[np.number]).columns
cat_cols = df_clean.select_dtypes(include=['object']).columns
for col in num_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
for col in cat_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

df_clean.to_csv('/home/claude/credit_risk_project/loan_data_clean.csv', index=False)

print("=== DATA VALIDATION REPORT ===")
for k, v in validation_report.items():
    print(f"{k}: {v}")
print(f"\nRecords after cleaning: {len(df_clean):,} (removed {len(df) - len(df_clean):,})")
print(f"Clean dataset default rate: {df_clean['loan_status'].mean():.2%}")
