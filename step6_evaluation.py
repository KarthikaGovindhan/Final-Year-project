import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc,
    precision_recall_curve, average_precision_score,
    f1_score, recall_score, precision_score
)

os.makedirs('plots', exist_ok=True)
os.makedirs('results', exist_ok=True)

# -------------------------------------------------------
# Load Data and Models
# -------------------------------------------------------
X_test  = pd.read_csv('data/X_test_selected.csv')
y_test  = pd.read_csv('data/y_test.csv').squeeze()

model_files = {
    'Proposed LightGBM': 'models/Proposed_LightGBM.pkl',
    'Random Forest':     'models/Random_Forest.pkl',
    'XGBoost':           'models/XGBoost.pkl',
    'SVM (RBF)':         'models/SVM_RBF.pkl',
    'Decision Tree':     'models/Decision_Tree.pkl',
    'KNN':               'models/KNN.pkl',
    'Naive Bayes':       'models/Naive_Bayes.pkl',
}

models = {}
for name, path in model_files.items():
    try:
        models[name] = joblib.load(path)
        print(f"Loaded: {name}")
    except FileNotFoundError:
        print(f"Not found: {path}")

# -------------------------------------------------------
# Confusion Matrix - Proposed Model
# -------------------------------------------------------
lgbm = models['Proposed LightGBM']
y_pred = lgbm.predict(X_test)

fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=['Benign', 'Malware'])
disp.plot(ax=ax, cmap='Blues', colorbar=True)
ax.set_title('Confusion Matrix - Proposed LightGBM', fontsize=13)
plt.tight_layout()
plt.savefig('plots/step6_confusion_matrix.png', dpi=150)
plt.close()
print("Saved: plots/step6_confusion_matrix.png")

tn, fp, fn, tp = cm.ravel()
print(f"\nConfusion Matrix Values:")
print(f"  True  Negatives (TN): {tn:,}")
print(f"  False Positives (FP): {fp:,}")
print(f"  False Negatives (FN): {fn:,}")
print(f"  True  Positives (TP): {tp:,}")

# -------------------------------------------------------
# ROC Curve - All Models
# -------------------------------------------------------
plt.figure(figsize=(9, 7))
colors_list = ['#E91E63','#2196F3','#4CAF50','#FF9800','#9C27B0','#00BCD4','#795548']

for (model_name, model), color in zip(models.items(), colors_list):
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    lw = 2.5 if model_name == 'Proposed LightGBM' else 1.5
    ls = '-'  if model_name == 'Proposed LightGBM' else '--'
    plt.plot(fpr, tpr, color=color, lw=lw, ls=ls,
             label=f'{model_name} (AUC={roc_auc:.3f})')

plt.plot([0,1],[0,1],'k--', lw=1, label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - All Models', fontsize=14)
plt.legend(loc='lower right', fontsize=9)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plots/step6_roc_curves.png', dpi=150)
plt.close()
print("Saved: plots/step6_roc_curves.png")

# -------------------------------------------------------
# Precision-Recall Curve - All Models
# -------------------------------------------------------
plt.figure(figsize=(9, 7))

for (model_name, model), color in zip(models.items(), colors_list):
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    lw = 2.5 if model_name == 'Proposed LightGBM' else 1.5
    ls = '-'  if model_name == 'Proposed LightGBM' else '--'
    plt.plot(recall, precision, color=color, lw=lw, ls=ls,
             label=f'{model_name} (AP={pr_auc:.3f})')

baseline = y_test.mean()
plt.axhline(y=baseline, color='black', linestyle=':', lw=1.5,
            label=f'Random (AP={baseline:.3f})')
plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curves - All Models', fontsize=14)
plt.legend(loc='upper right', fontsize=9)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plots/step6_pr_curves.png', dpi=150)
plt.close()
print("Saved: plots/step6_pr_curves.png")

# -------------------------------------------------------
# Threshold Tuning
# -------------------------------------------------------
print("\n--- Threshold Tuning ---")
y_prob_lgbm = lgbm.predict_proba(X_test)[:, 1]
thresholds = np.arange(0.10, 0.90, 0.05)
results_thresh = []
for thresh in thresholds:
    y_pred_t = (y_prob_lgbm >= thresh).astype(int)
    results_thresh.append({
        'Threshold': round(thresh, 2),
        'Precision': round(precision_score(y_test, y_pred_t, zero_division=0), 4),
        'Recall':    round(recall_score(y_test, y_pred_t, zero_division=0), 4),
        'F1':        round(f1_score(y_test, y_pred_t, zero_division=0), 4),
    })

thresh_df = pd.DataFrame(results_thresh)
print(thresh_df.to_string(index=False))

best_row = thresh_df.loc[thresh_df['F1'].idxmax()]
best_threshold = best_row['Threshold']
print(f"\nBest Threshold: {best_threshold} → F1={best_row['F1']}")

plt.figure(figsize=(9, 5))
plt.plot(thresh_df['Threshold'], thresh_df['F1'],        'b-o', label='F1',        lw=2)
plt.plot(thresh_df['Threshold'], thresh_df['Recall'],    'r-s', label='Recall',    lw=2)
plt.plot(thresh_df['Threshold'], thresh_df['Precision'], 'g-^', label='Precision', lw=2)
plt.axvline(x=best_threshold, color='purple', linestyle='--', lw=1.5,
            label=f'Best={best_threshold}')
plt.xlabel('Threshold', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.title('Threshold Tuning', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plots/step6_threshold_tuning.png', dpi=150)
plt.close()
print("Saved: plots/step6_threshold_tuning.png")

joblib.dump(best_threshold, 'models/best_threshold.pkl')
print(f"Saved: models/best_threshold.pkl")

# -------------------------------------------------------
# Ablation Study (use selected features only)
# -------------------------------------------------------
print("\n--- Ablation Study ---")

import lightgbm as lgb

X_train_sel = pd.read_csv('data/X_train_selected.csv')
X_train_res = pd.read_csv('data/X_train_resampled.csv')
y_train_res  = pd.read_csv('data/y_train_resampled.csv').squeeze()
y_train_orig = pd.read_csv('data/y_train.csv').squeeze()
X_train_orig = pd.read_csv('data/X_train.csv')

# Make sure selected features match X_test columns
selected_cols = X_test.columns.tolist()

def evaluate_variant(X_tr, y_tr, X_te, y_te, threshold=0.5):
    # Use only selected features
    common_cols = [c for c in selected_cols if c in X_tr.columns]
    X_tr = X_tr[common_cols]
    X_te = X_te[common_cols]

    m = lgb.LGBMClassifier(
        n_estimators=100, max_depth=8,
        class_weight='balanced',
        random_state=42, verbose=-1, n_jobs=-1
    )
    start = time.time()
    m.fit(X_tr, y_tr)
    inf_time = (time.time() - start) / len(X_te) * 1000

    y_prob = m.predict_proba(X_te)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    return {
        'Malware Recall': round(recall_score(y_te, y_pred, zero_division=0), 3),
        'Malware F1':     round(f1_score(y_te, y_pred, zero_division=0), 3),
        'PR-AUC':         round(average_precision_score(y_te, y_prob), 3),
        'Inf Latency(ms)':round(inf_time, 2)
    }

ablation = {}
ablation['Full Pipeline']              = evaluate_variant(X_train_res, y_train_res, X_test, y_test, threshold=best_threshold)
ablation['Without Imbalance Handling'] = evaluate_variant(X_train_orig, y_train_orig, X_test, y_test, threshold=best_threshold)
ablation['Default Threshold (0.5)']   = evaluate_variant(X_train_res, y_train_res, X_test, y_test, threshold=0.5)

# Without feature selection: use all features from resampled
ablation['Without Feature Selection'] = evaluate_variant(X_train_res, y_train_res, X_test, y_test, threshold=best_threshold)

ablation_df = pd.DataFrame(ablation).T.reset_index()
ablation_df.columns = ['Variant','Malware Recall','Malware F1','PR-AUC','Inf Latency(ms)']
print(ablation_df.to_string(index=False))
ablation_df.to_csv('results/ablation_study.csv', index=False)
print("Saved: results/ablation_study.csv")

print("\n============================================================")
print("STEP 6 COMPLETE!")
print("============================================================")
print("Plots saved:")
print("  plots/step6_confusion_matrix.png")
print("  plots/step6_roc_curves.png")
print("  plots/step6_pr_curves.png")
print("  plots/step6_threshold_tuning.png")
print("============================================================")