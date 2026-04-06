import pandas as pd
import numpy as np
import time
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)

RANDOM_SEED = 42

# -------------------------------------------------------
# Load Data
# -------------------------------------------------------
X_train = pd.read_csv('data/X_train_selected.csv')
y_train = pd.read_csv('data/y_train_resampled.csv').squeeze()
X_test  = pd.read_csv('data/X_test_selected.csv')
y_test  = pd.read_csv('data/y_test.csv').squeeze()

class_weight_dict = joblib.load('models/class_weights.pkl')

print(f"X_train: {X_train.shape}")
print(f"X_test:  {X_test.shape}")

# SVM-க்கு 10000 samples மட்டும் use பண்ணுவோம் (speed-க்காக)
SVM_SAMPLE = 10000
from sklearn.utils import resample
X_svm, y_svm = resample(X_train, y_train,
                         n_samples=SVM_SAMPLE,
                         random_state=RANDOM_SEED,
                         stratify=y_train)
print(f"SVM training sample: {X_svm.shape}")

# -------------------------------------------------------
# Define All Models
# -------------------------------------------------------
models = {
    'Proposed LightGBM': (lgb.LGBMClassifier(
        n_estimators=200, max_depth=8, num_leaves=31,
        learning_rate=0.05, min_child_samples=20,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1,
        class_weight='balanced',
        random_state=RANDOM_SEED, n_jobs=-1, verbose=-1
    ), X_train, y_train),

    'Random Forest': (RandomForestClassifier(
        n_estimators=100, max_depth=10,
        class_weight='balanced',
        random_state=RANDOM_SEED, n_jobs=-1
    ), X_train, y_train),

    'XGBoost': (xgb.XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        scale_pos_weight=class_weight_dict[1]/class_weight_dict[0],
        eval_metric='logloss',
        random_state=RANDOM_SEED, n_jobs=-1, verbosity=0
    ), X_train, y_train),

    'SVM (RBF)': (SVC(
        kernel='rbf', C=1.0, gamma='scale',
        class_weight='balanced',
        probability=True,
        random_state=RANDOM_SEED
    ), X_svm, y_svm),   # SVM uses small sample

    'Decision Tree': (DecisionTreeClassifier(
        max_depth=10, class_weight='balanced',
        random_state=RANDOM_SEED
    ), X_train, y_train),

    'KNN': (KNeighborsClassifier(
        n_neighbors=5, n_jobs=-1
    ), X_train, y_train),

    'Naive Bayes': (GaussianNB(),
    X_train, y_train),
}

# -------------------------------------------------------
# Train and Evaluate All Models
# -------------------------------------------------------
results = []

print("\n" + "="*70)
print("TRAINING ALL MODELS")
print("="*70)

for model_name, (model, X_tr, y_tr) in models.items():
    print(f"\nTraining: {model_name} ...")
    if model_name == 'SVM (RBF)':
        print(f"  (Using {SVM_SAMPLE} samples for speed)")

    start_time = time.time()
    model.fit(X_tr, y_tr)
    train_time = time.time() - start_time

    # Inference
    start_inf = time.time()
    y_pred = model.predict(X_test)
    inf_time = (time.time() - start_inf) / len(X_test) * 1000

    # Probabilities
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)

    # Metrics
    acc     = accuracy_score(y_test, y_pred)
    prec    = precision_score(y_test, y_pred, zero_division=0)
    rec     = recall_score(y_test, y_pred, zero_division=0)
    f1      = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc  = average_precision_score(y_test, y_prob)

    results.append({
        'Model':            model_name,
        'Accuracy':         round(acc,     4),
        'Precision':        round(prec,    4),
        'Recall':           round(rec,     4),
        'F1':               round(f1,      4),
        'ROC-AUC':          round(roc_auc, 4),
        'PR-AUC':           round(pr_auc,  4),
        'Train Time (s)':   round(train_time, 2),
        'Inf Latency (ms)': round(inf_time,   3)
    })

    print(f"  Accuracy={acc:.4f} | Precision={prec:.4f} | Recall={rec:.4f} | F1={f1:.4f}")
    print(f"  ROC-AUC={roc_auc:.4f} | PR-AUC={pr_auc:.4f}")
    print(f"  Train time: {train_time:.2f}s | Inf latency: {inf_time:.3f} ms/sample")

    safe_name = model_name.replace(' ','_').replace('(','').replace(')','')
    joblib.dump(model, f'models/{safe_name}.pkl')
    print(f"  Saved: models/{safe_name}.pkl")

# -------------------------------------------------------
# Results Table
# -------------------------------------------------------
results_df = pd.DataFrame(results).sort_values('PR-AUC', ascending=False).reset_index(drop=True)

print("\n" + "="*70)
print("RESULTS COMPARISON TABLE")
print("="*70)
print(results_df.to_string(index=False))
results_df.to_csv('results/model_comparison.csv', index=False)
print("\nSaved: results/model_comparison.csv")

# -------------------------------------------------------
# Full Report - Proposed LightGBM
# -------------------------------------------------------
print("\n" + "="*50)
print("PROPOSED LightGBM - Classification Report")
print("="*50)
lgbm_model = models['Proposed LightGBM'][0]
y_pred_lgbm = lgbm_model.predict(X_test)
print(classification_report(y_test, y_pred_lgbm,
      target_names=['Benign', 'Malware']))

cm = confusion_matrix(y_test, y_pred_lgbm)
tn, fp, fn, tp = cm.ravel()
print(f"True  Negatives (TN): {tn:,}")
print(f"False Positives (FP): {fp:,}")
print(f"False Negatives (FN): {fn:,}")
print(f"True  Positives (TP): {tp:,}")

# -------------------------------------------------------
# Cross Validation
# -------------------------------------------------------
print("\n--- 5-Fold Cross Validation (Proposed LightGBM) ---")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
cv_f1 = cross_val_score(
    lgb.LGBMClassifier(n_estimators=100, max_depth=8,
                       class_weight='balanced', random_state=42,
                       verbose=-1, n_jobs=-1),
    X_train, y_train, cv=cv, scoring='f1', n_jobs=-1
)
print(f"CV F1: {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
print(f"Fold scores: {[round(s,4) for s in cv_f1]}")

pd.DataFrame({'Fold': range(1,6), 'F1': cv_f1}).to_csv(
    'results/cross_validation.csv', index=False)

print("\n============================================================")
print("STEP 5 COMPLETE!")
print("============================================================")
print(f"Best model : {results_df.iloc[0]['Model']}")
print(f"Best PR-AUC: {results_df.iloc[0]['PR-AUC']}")
print("============================================================")