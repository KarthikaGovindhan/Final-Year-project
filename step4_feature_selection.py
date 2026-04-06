"""
=============================================================
STEP 4: FEATURE SELECTION
=============================================================
Project: Lightweight Explainable Models for Network-Based IoT Malware Detection

This step covers:
- Feature importance using Random Forest
- Recursive Feature Elimination (RFE)
- Variance Threshold (remove near-zero variance features)
- Selecting Top-K features for lightweight deployment
- Saving final feature list
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (
    SelectKBest, f_classif, mutual_info_classif,
    RFE, VarianceThreshold
)
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('plots', exist_ok=True)
os.makedirs('models', exist_ok=True)

# -------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------
TOP_K_FEATURES = 20     # Select top 20 features for lightweight model
RANDOM_SEED    = 42

# -------------------------------------------------------
# 4.1 LOAD RESAMPLED TRAINING DATA
# -------------------------------------------------------
X_train = pd.read_csv('data/X_train_resampled.csv')
y_train = pd.read_csv('data/y_train_resampled.csv').squeeze()
X_test  = pd.read_csv('data/X_test.csv')
y_test  = pd.read_csv('data/y_test.csv').squeeze()

print(f"X_train shape: {X_train.shape}")
print(f"Total features: {X_train.shape[1]}")

# -------------------------------------------------------
# 4.2 REMOVE NEAR-ZERO VARIANCE FEATURES
# -------------------------------------------------------
print("\n--- Variance Threshold Filter ---")
vt = VarianceThreshold(threshold=0.01)    # Remove features with < 1% variance
vt.fit(X_train)

removed_features = X_train.columns[~vt.get_support()].tolist()
print(f"Features removed (near-zero variance): {len(removed_features)}")
if removed_features:
    print(f"  Removed: {removed_features[:10]}")

X_train_vt = pd.DataFrame(vt.transform(X_train),
                            columns=X_train.columns[vt.get_support()])
X_test_vt  = pd.DataFrame(vt.transform(X_test),
                            columns=X_test.columns[vt.get_support()])

print(f"After variance filter: {X_train_vt.shape[1]} features remaining")

# -------------------------------------------------------
# 4.3 RANDOM FOREST FEATURE IMPORTANCE
# -------------------------------------------------------
print("\n--- Random Forest Feature Importance ---")
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=RANDOM_SEED,
    n_jobs=-1,
    class_weight='balanced'
)
rf.fit(X_train_vt, y_train)

feature_importances = pd.DataFrame({
    'Feature': X_train_vt.columns,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False).reset_index(drop=True)

print(f"\nTop 20 Features by RF Importance:")
print(feature_importances.head(20).to_string(index=False))

# Plot top 20
plt.figure(figsize=(10, 8))
top20 = feature_importances.head(20)
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top20)))
plt.barh(range(len(top20)), top20['Importance'].values,
         color=colors, edgecolor='black')
plt.yticks(range(len(top20)), top20['Feature'].values)
plt.xlabel('Feature Importance Score', fontsize=12)
plt.title('Top 20 Features - Random Forest Importance', fontsize=14)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('plots/step4_rf_feature_importance.png', dpi=150)
plt.show()
print("Saved: plots/step4_rf_feature_importance.png")

# -------------------------------------------------------
# 4.4 MUTUAL INFORMATION SCORES
# -------------------------------------------------------
print("\n--- Mutual Information Feature Selection ---")
mi_selector = SelectKBest(mutual_info_classif, k=TOP_K_FEATURES)
mi_selector.fit(X_train_vt, y_train)

mi_scores = pd.DataFrame({
    'Feature': X_train_vt.columns,
    'MI_Score': mi_selector.scores_
}).sort_values('MI_Score', ascending=False).reset_index(drop=True)

print(f"Top 20 Features by Mutual Information:")
print(mi_scores.head(20).to_string(index=False))

# -------------------------------------------------------
# 4.5 COMBINE RANKINGS - SELECT FINAL TOP-K FEATURES
# -------------------------------------------------------
print(f"\n--- Selecting Final Top {TOP_K_FEATURES} Features ---")

# Rank by RF importance
feature_importances['RF_Rank'] = range(1, len(feature_importances) + 1)

# Rank by MI score
mi_scores['MI_Rank'] = range(1, len(mi_scores) + 1)

# Combine rankings
combined = feature_importances.merge(mi_scores[['Feature', 'MI_Rank']], on='Feature')
combined['Combined_Rank'] = combined['RF_Rank'] + combined['MI_Rank']
combined = combined.sort_values('Combined_Rank').reset_index(drop=True)

selected_features = combined['Feature'].head(TOP_K_FEATURES).tolist()

print(f"Selected {len(selected_features)} features:")
for i, f in enumerate(selected_features, 1):
    print(f"  {i:2}. {f}")

# -------------------------------------------------------
# 4.6 CREATE REDUCED FEATURE DATASETS
# -------------------------------------------------------
X_train_selected = X_train_vt[selected_features]
X_test_selected  = X_test_vt[selected_features]

print(f"\nX_train after feature selection: {X_train_selected.shape}")
print(f"X_test  after feature selection: {X_test_selected.shape}")
print(f"Feature reduction: {X_train_vt.shape[1]} → {len(selected_features)} features")

# -------------------------------------------------------
# 4.7 FEATURE CORRELATION AMONG SELECTED FEATURES
# -------------------------------------------------------
plt.figure(figsize=(12, 10))
corr = X_train_selected.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f',
            cmap='coolwarm', center=0, linewidths=0.5,
            cbar_kws={"shrink": 0.8})
plt.title(f'Correlation Matrix - Selected {TOP_K_FEATURES} Features', fontsize=14)
plt.tight_layout()
plt.savefig('plots/step4_selected_feature_correlation.png', dpi=150)
plt.show()
print("Saved: plots/step4_selected_feature_correlation.png")

# -------------------------------------------------------
# 4.8 SAVE SELECTED FEATURES AND DATA
# -------------------------------------------------------
X_train_selected.to_csv('data/X_train_selected.csv', index=False)
X_test_selected.to_csv('data/X_test_selected.csv', index=False)
pd.Series(selected_features).to_csv('data/selected_features.csv', index=False, header=True)

feature_importances.to_csv('data/feature_importance_scores.csv', index=False)
joblib.dump(selected_features, 'models/selected_features.pkl')

print("\nSaved:")
print("  data/X_train_selected.csv")
print("  data/X_test_selected.csv")
print("  data/selected_features.csv")
print("  models/selected_features.pkl")

print(f"\n[STEP 4 COMPLETE] Feature selection done.")
print(f"Reduced from {X_train_vt.shape[1]} to {len(selected_features)} features.")
print("This reduces inference latency and model size for edge deployment.")
