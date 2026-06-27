"""
Credit Risk Analytics & Loan Default Prediction
Step 1.5: SQL-based Data Extraction

Loads the raw loan dataset into a local SQLite database and uses SQL
to filter and pull the analysis-ready extract before handing off to
Python for validation and modeling.
"""

import sqlite3
import pandas as pd

# ---- Load raw CSV into SQLite ----
df_raw = pd.read_csv('/home/claude/credit_risk_project/loan_data_raw.csv')

conn = sqlite3.connect('/home/claude/credit_risk_project/loans.db')
df_raw.to_sql('loans', conn, if_exists='replace', index=False)
print(f"Loaded {len(df_raw):,} rows into SQLite table 'loans'")

# ---- SQL: pull only loans with a resolved outcome and core fields present ----
query = """
SELECT *
FROM loans
WHERE loan_status IN (0, 1)
  AND annual_inc IS NOT NULL
  AND dti IS NOT NULL
"""
df_extracted = pd.read_sql(query, conn)
print(f"Rows after SQL filter: {len(df_extracted):,} (removed {len(df_raw) - len(df_extracted):,})")

# ---- Quick SQL check: default rate by grade (sanity check on the extract) ----
check_query = """
SELECT grade, COUNT(*) AS n_loans, AVG(loan_status) AS default_rate
FROM loans
GROUP BY grade
ORDER BY grade
"""
print("\nDefault rate by grade (SQL GROUP BY check):")
print(pd.read_sql(check_query, conn))

conn.close()

df_extracted.to_csv('/home/claude/credit_risk_project/loan_data_raw.csv', index=False)
print("\nSQL-extracted data saved, ready for validation + modeling pipeline.")

