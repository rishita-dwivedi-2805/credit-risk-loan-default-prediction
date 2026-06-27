"""
Credit Risk Analytics & Loan Default Prediction
Step 3: Feature Engineering + Model Training
Models: Logistic Regression, Random Forest, XGBoost
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, roc_curve
import xgboost as xgb
import joblib

df = pd.read_csv('/home/claude/credit_risk_project/loan_data_clean.csv')

# ---- Feature engineering ----
df['credit_util_x_dti'] = df['revol_util'] * df['dti'] / 100  # interaction feature
df['income_to_loan_ratio'] = df['annual_inc'] / df['loan_amnt']
df['acc_utilization_ratio'] = df['open_acc'] / df['total_acc'].replace(0, 1)

cat_cols = ['term', 'grade', 'home_ownership', 'verification_status', 'purpose']
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col + '_enc'] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

feature_cols = [
    'loan_amnt', 'int_rate', 'installment', 'emp_length_num', 'annual_inc',
    'dti', 'open_acc', 'total_acc', 'revol_util', 'delinq_2yrs',
    'inq_last_6mths', 'pub_rec', 'credit_history_years',
    'credit_util_x_dti', 'income_to_loan_ratio', 'acc_utilization_ratio',
    'term_enc', 'grade_enc', 'home_ownership_enc', 'verification_status_enc', 'purpose_enc'
]

X = df[feature_cols]
y = df['loan_status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

results = {}

# ---- Model 1: Logistic Regression ----
log_reg = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
log_reg.fit(X_train_scaled, y_train)
lr_probs = log_reg.predict_proba(X_test_scaled)[:, 1]
results['Logistic Regression'] = roc_auc_score(y_test, lr_probs)

# ---- Model 2: Random Forest ----
rf = RandomForestClassifier(
    n_estimators=300, max_depth=10, min_samples_leaf=20,
    class_weight='balanced', random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)
rf_probs = rf.predict_proba(X_test)[:, 1]
results['Random Forest'] = roc_auc_score(y_test, rf_probs)

# ---- Model 3: XGBoost ----
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_model = xgb.XGBClassifier(
    n_estimators=400, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric='auc', random_state=42, n_jobs=-1
)
xgb_model.fit(X_train, y_train)
xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
results['XGBoost'] = roc_auc_score(y_test, xgb_probs)

print("=== MODEL PERFORMANCE (AUC-ROC) ===")
for model_name, auc in results.items():
    print(f"{model_name}: {auc:.4f}")

best_model_name = max(results, key=results.get)
print(f"\nBest model: {best_model_name} (AUC-ROC: {results[best_model_name]:.4f})")

print(f"\n=== XGBoost Classification Report (threshold=0.5) ===")
xgb_preds = (xgb_probs >= 0.5).astype(int)
print(classification_report(y_test, xgb_preds, target_names=['Fully Paid', 'Default']))

# ---- Feature importance (XGBoost) ----
importance = pd.Series(xgb_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\n=== Top 10 Feature Importances (XGBoost) ===")
print(importance.head(10))

# ---- Save everything for reporting / app ----
joblib.dump(xgb_model, '/home/claude/credit_risk_project/xgb_model.pkl')
joblib.dump(rf, '/home/claude/credit_risk_project/rf_model.pkl')
joblib.dump(log_reg, '/home/claude/credit_risk_project/logreg_model.pkl')
joblib.dump(scaler, '/home/claude/credit_risk_project/scaler.pkl')

# save test predictions + results for charts
test_results_df = X_test.copy()
test_results_df['actual'] = y_test.values
test_results_df['xgb_prob'] = xgb_probs
test_results_df['rf_prob'] = rf_probs
test_results_df['lr_prob'] = lr_probs
test_results_df.to_csv('/home/claude/credit_risk_project/test_predictions.csv', index=False)

importance.to_csv('/home/claude/credit_risk_project/feature_importance.csv', header=['importance'])

pd.Series(results).to_csv('/home/claude/credit_risk_project/model_results.csv', header=['auc_roc'])

print("\nAll models and results saved.")
