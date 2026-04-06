import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('plots', exist_ok=True)
os.makedirs('results', exist_ok=True)

# -------------------------------------------------------
# Load Model and Data
# -------------------------------------------------------
lgbm   = joblib.load('models/Proposed_LightGBM.pkl')
X_test = pd.read_csv('data/X_test_selected.csv')
y_test = pd.read_csv('data/y_test.csv').squeeze()

print(f"X_test shape: {X_test.shape}")
print("Creating SHAP explainer for LightGBM...")

# -------------------------------------------------------
# SHAP Explainer
# -------------------------------------------------------
explainer = shap.TreeExplainer(lgbm)

sample_size = min(1000, len(X_test))
X_sample = X_test.sample(n=sample_size, random_state=42).reset_index(drop=True)

print(f"Computing SHAP values for {sample_size} samples...")
shap_values = explainer.shap_values(X_sample)

if isinstance(shap_values, list):
    shap_vals_malware = shap_values[1]
else:
    shap_vals_malware = shap_values

print(f"SHAP values shape: {shap_vals_malware.shape}")

# -------------------------------------------------------
# Plot 1: Global SHAP Bar Chart
# -------------------------------------------------------
print("\nPlotting: Global SHAP Feature Importance (Bar)...")
plt.figure(figsize=(10, 7))
shap.summary_plot(shap_vals_malware, X_sample,
                  plot_type='bar', max_display=20, show=False)
plt.title('SHAP Global Feature Importance (Mean |SHAP Value|)', fontsize=13)
plt.tight_layout()
plt.savefig('plots/step7_shap_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: plots/step7_shap_bar.png")

# -------------------------------------------------------
# Plot 2: SHAP Beeswarm
# -------------------------------------------------------
print("\nPlotting: SHAP Beeswarm Summary Plot...")
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_vals_malware, X_sample,
                  plot_type='dot', max_display=20, show=False)
plt.title('SHAP Feature Impact Distribution', fontsize=13)
plt.tight_layout()
plt.savefig('plots/step7_shap_beeswarm.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: plots/step7_shap_beeswarm.png")

# -------------------------------------------------------
# Plot 3: Waterfall (Local explanation)
# -------------------------------------------------------
print("\nPlotting: SHAP Waterfall...")
y_pred = lgbm.predict(X_test)
malware_indices = np.where((y_test.values == 1) & (y_pred == 1))[0]

if len(malware_indices) > 0:
    idx = malware_indices[0]
    X_single = X_test.iloc[[idx]]
    shap_single = explainer(X_single)
    plt.figure(figsize=(10, 6))
    shap.waterfall_plot(shap_single[0], max_display=15, show=False)
    plt.title(f'Local SHAP Explanation - Malware Alert (Sample #{idx})', fontsize=12)
    plt.tight_layout()
    plt.savefig('plots/step7_shap_waterfall.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: plots/step7_shap_waterfall.png")

# -------------------------------------------------------
# Plot 4: Dependence Plots
# -------------------------------------------------------
mean_shap = np.abs(shap_vals_malware).mean(axis=0)
top3_idx  = np.argsort(mean_shap)[::-1][:3]
top3_names = X_sample.columns[top3_idx].tolist()
print(f"\nTop 3 features: {top3_names}")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, feat in zip(axes, top3_names):
    shap.dependence_plot(feat, shap_vals_malware, X_sample,
                         interaction_index='auto', ax=ax, show=False)
    ax.set_title(f'SHAP Dependence: {feat}', fontsize=10)
plt.suptitle('SHAP Dependence Plots - Top 3 Features', fontsize=13)
plt.tight_layout()
plt.savefig('plots/step7_shap_dependence.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: plots/step7_shap_dependence.png")

# -------------------------------------------------------
# SHAP Feature Importance Table
# -------------------------------------------------------
shap_importance = pd.DataFrame({
    'Feature':              X_sample.columns,
    'Mean |SHAP Value|':    np.abs(shap_vals_malware).mean(axis=0),
    'Positive Impact (%)':  (shap_vals_malware > 0).mean(axis=0) * 100,
    'Negative Impact (%)':  (shap_vals_malware < 0).mean(axis=0) * 100,
}).sort_values('Mean |SHAP Value|', ascending=False).reset_index(drop=True)

shap_importance['Rank'] = range(1, len(shap_importance)+1)
shap_importance = shap_importance[['Rank','Feature','Mean |SHAP Value|',
                                    'Positive Impact (%)','Negative Impact (%)']]

print("\n--- Top SHAP Features ---")
print(shap_importance.to_string(index=False))
shap_importance.to_csv('results/shap_feature_importance.csv', index=False)
print("Saved: results/shap_feature_importance.csv")

# -------------------------------------------------------
# Security Interpretation (CTU-IoT dataset specific)
# -------------------------------------------------------
security_map = {
    'id.resp_p':      'Destination port reveals service targeted — malware targets specific ports (SSH, Telnet, HTTP)',
    'duration':       'Very short or very long connections indicate scanning or C&C beaconing behavior',
    'orig_pkts':      'High packet count from source indicates port scanning or DDoS flooding',
    'orig_ip_bytes':  'Large byte volume from source suggests data exfiltration or attack traffic',
    'id.orig_p':      'Source port patterns reveal automated malware behavior vs human browsing',
    'orig_bytes':     'Payload size from source — malware often sends small repeated packets',
    'resp_ip_bytes':  'Response byte volume — low response may indicate refused/failed connections',
    'resp_pkts':      'Low response packet count suggests target did not respond (port scan behavior)',
    'resp_bytes':     'Small or zero response bytes indicate failed connections or blocked traffic',
    'missed_bytes':   'Missed bytes indicate packet loss or network anomalies during capture',
}

top10 = shap_importance.head(10)['Feature'].tolist()
interp_rows = []
for feat in top10:
    interp_rows.append({
        'Feature':                feat,
        'Mean |SHAP Value|':      round(shap_importance[shap_importance['Feature']==feat]['Mean |SHAP Value|'].values[0], 4),
        'Security Interpretation': security_map.get(feat, 'Anomalous traffic pattern'),
        'Operational Use':         'Flag and investigate' if feat in ['id.resp_p','duration','orig_pkts'] else 'Monitor and correlate'
    })

interp_df = pd.DataFrame(interp_rows)
print("\n--- SHAP Security Interpretation Table ---")
print(interp_df[['Feature','Security Interpretation']].to_string(index=False))
interp_df.to_csv('results/shap_security_interpretation.csv', index=False)
print("Saved: results/shap_security_interpretation.csv")

# -------------------------------------------------------
# Summary
# -------------------------------------------------------
print("\n============================================================")
print("STEP 7 COMPLETE!")
print("============================================================")
print("Top 3 most important features for malware detection:")
for i, row in shap_importance.head(3).iterrows():
    print(f"  {i+1}. {row['Feature']:20} SHAP={row['Mean |SHAP Value|']:.4f}")
print("\nKey plots saved:")
print("  plots/step7_shap_bar.png")
print("  plots/step7_shap_beeswarm.png")
print("  plots/step7_shap_waterfall.png")
print("  plots/step7_shap_dependence.png")
print("============================================================")