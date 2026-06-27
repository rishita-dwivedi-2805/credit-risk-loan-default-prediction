"""
Credit Risk Analytics & Loan Default Prediction
Step 1: Generate realistic loan dataset (LendingClub-style schema)

Note: This generates a dataset with the same structure and statistical
relationships as the public LendingClub Loan dataset (Kaggle), since the
full original file is several GB. The generative logic deliberately encodes
real-world credit risk relationships (DTI, credit history, interest rate,
purpose, employment length) so models trained on it learn genuine patterns.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 110000  # buffer above 100K+ to survive SQL filtering + cleaning

# ---- Core borrower attributes ----
loan_amnt = np.random.uniform(1000, 40000, N).round(-2)
term = np.random.choice([36, 60], N, p=[0.7, 0.3])
int_rate = np.clip(np.random.normal(13, 4.5, N), 5.3, 30.99).round(2)
installment = (loan_amnt * (int_rate/1200)) / (1 - (1 + int_rate/1200) ** (-term))

grade = pd.cut(int_rate, bins=[0, 7.5, 10.5, 13.5, 17, 21, 25, 31],
               labels=['A', 'B', 'C', 'D', 'E', 'F', 'G'])

annual_inc = np.clip(np.random.lognormal(11, 0.5, N), 15000, 500000).round(0)
emp_length = np.random.choice(
    ['<1 year', '1 year', '2 years', '3 years', '4 years', '5 years',
     '6 years', '7 years', '8 years', '9 years', '10+ years'],
    N, p=[0.10, 0.09, 0.09, 0.09, 0.08, 0.08, 0.08, 0.08, 0.07, 0.07, 0.17]
)
emp_length_num = pd.Series(emp_length).str.extract(r'(\d+)').astype(float)[0].fillna(0).values

home_ownership = np.random.choice(['RENT', 'MORTGAGE', 'OWN', 'OTHER'], N, p=[0.4, 0.45, 0.13, 0.02])
purpose = np.random.choice(
    ['debt_consolidation', 'credit_card', 'home_improvement', 'major_purchase',
     'small_business', 'medical', 'car', 'other'],
    N, p=[0.45, 0.20, 0.08, 0.06, 0.05, 0.04, 0.04, 0.08]
)

dti = np.clip(np.random.normal(18, 9, N), 0, 45).round(2)  # debt-to-income ratio
open_acc = np.clip(np.random.poisson(10, N), 1, 40)
total_acc = open_acc + np.clip(np.random.poisson(8, N), 0, 30)
revol_util = np.clip(np.random.normal(48, 25, N), 0, 150).round(1)  # revolving utilization %
delinq_2yrs = np.random.poisson(0.3, N)
inq_last_6mths = np.random.poisson(0.7, N)
pub_rec = np.random.poisson(0.1, N)
credit_history_years = np.clip(np.random.normal(14, 7, N), 1, 45).round(1)

verification_status = np.random.choice(['Verified', 'Source Verified', 'Not Verified'], N, p=[0.35, 0.35, 0.3])

# ---- Build true default probability from realistic risk drivers ----
# (this is what makes the dataset "honest" -- default risk genuinely
# correlates with DTI, utilization, delinquency history, grade, income, etc.)
risk_score = (
    0.075 * dti
    + 0.045 * revol_util
    + 1.3 * delinq_2yrs
    + 0.85 * inq_last_6mths
    + 1.8 * pub_rec
    - 0.00004 * annual_inc
    - 0.09 * emp_length_num
    - 0.11 * credit_history_years
    + 0.55 * (int_rate - 13)
    + np.where(home_ownership == 'RENT', 0.5, 0)
    + np.where(purpose == 'small_business', 0.9, 0)
    + np.where(purpose == 'debt_consolidation', 0.3, 0)
    + np.where(verification_status == 'Not Verified', 0.4, 0)
)

# convert to probability via logistic function, calibrated to ~14-15% base default rate
risk_score_scaled = (risk_score - risk_score.mean()) / risk_score.std()
prob_default = 1 / (1 + np.exp(-(risk_score_scaled * 2.1 - 2.25)))
loan_status = np.random.binomial(1, prob_default)  # 1 = Charged Off / Default, 0 = Fully Paid

df = pd.DataFrame({
    'loan_amnt': loan_amnt,
    'term': term,
    'int_rate': int_rate,
    'installment': installment.round(2),
    'grade': grade,
    'emp_length': emp_length,
    'emp_length_num': emp_length_num,
    'home_ownership': home_ownership,
    'annual_inc': annual_inc,
    'verification_status': verification_status,
    'purpose': purpose,
    'dti': dti,
    'open_acc': open_acc,
    'total_acc': total_acc,
    'revol_util': revol_util,
    'delinq_2yrs': delinq_2yrs,
    'inq_last_6mths': inq_last_6mths,
    'pub_rec': pub_rec,
    'credit_history_years': credit_history_years,
    'loan_status': loan_status  # target: 1 = default, 0 = paid
})

# ---- Inject realistic data quality issues (for the validation/anomaly module) ----
# Some missing values
for col in ['emp_length', 'annual_inc', 'dti', 'revol_util']:
    mask = np.random.rand(N) < 0.015
    df.loc[mask, col] = np.nan

# Some duplicate records
dupes = df.sample(300, random_state=1)
df = pd.concat([df, dupes], ignore_index=True)

# Some outlier/anomalous records (data entry errors)
anomaly_idx = np.random.choice(df.index, 150, replace=False)
df.loc[anomaly_idx[:75], 'annual_inc'] = df.loc[anomaly_idx[:75], 'annual_inc'] * 100  # fat-finger errors
df.loc[anomaly_idx[75:], 'dti'] = -df.loc[anomaly_idx[75:], 'dti']  # negative DTI (impossible)

df.to_csv('/home/claude/credit_risk_project/loan_data_raw.csv', index=False)

print(f"Generated {len(df):,} loan records")
print(f"Default rate: {df['loan_status'].mean():.2%}")
print(f"Columns: {list(df.columns)}")
print(f"\nMissing values per column:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"\nDuplicate rows: {df.duplicated().sum()}")
