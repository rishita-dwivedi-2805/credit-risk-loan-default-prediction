import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

plt.rcParams['font.family'] = 'DejaVu Sans'

test_df = pd.read_csv('/home/claude/credit_risk_project/test_predictions.csv')
y_test = test_df['actual']

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ---- ROC curves ----
ax = axes[0]
for col, label, color in [('lr_prob', 'Logistic Regression', '#6B7280'),
                            ('rf_prob', 'Random Forest', '#3B82F6'),
                            ('xgb_prob', 'XGBoost', '#DC2626')]:
    fpr, tpr, _ = roc_curve(y_test, test_df[col])
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, label=f'{label} (AUC = {roc_auc:.3f})', color=color, linewidth=2)

ax.plot([0, 1], [0, 1], linestyle='--', color='gray', linewidth=1)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves: Loan Default Prediction Models')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)

# ---- Feature importance ----
ax2 = axes[1]
imp_df = pd.read_csv('/home/claude/credit_risk_project/feature_importance.csv').head(10)
imp_df.columns = ['feature', 'importance']
imp_df = imp_df.sort_values('importance')
ax2.barh(imp_df['feature'], imp_df['importance'], color='#DC2626', alpha=0.8)
ax2.set_xlabel('Importance')
ax2.set_title('Top 10 Feature Importances (XGBoost)')
ax2.grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('/home/claude/credit_risk_project/model_performance.png', dpi=150, bbox_inches='tight')
print("Chart saved.")
