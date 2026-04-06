import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
import warnings
warnings.filterwarnings('ignore')

# -------------------------------------------------------
# Create necessary folders
# -------------------------------------------------------
os.makedirs('plots', exist_ok=True)
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)
print("Folders created: plots, data, models, results")

# -------------------------------------------------------
# Load all CSV files (pipe separated)
# -------------------------------------------------------
files = glob.glob('data/CTU-IoT-Malware-Capture-*.csv')
print(f"\nFound {len(files)} CSV files")

dfs = []
for f in files:
    size_mb = os.path.getsize(f) / (1024 * 1024)
    print(f"  Loading: {os.path.basename(f)} ({size_mb:.1f} MB)...")
    try:
        temp = pd.read_csv(f, sep='|', low_memory=False, nrows=50000)
        dfs.append(temp)
        print(f"  Done! Shape: {temp.shape}")
    except Exception as e:
        print(f"  Skipped: {e}")

df = pd.concat(dfs, ignore_index=True)
print(f"\nAll files combined!")

# -------------------------------------------------------
# Clean column names (remove spaces)
# -------------------------------------------------------
df.columns = df.columns.str.strip()

# -------------------------------------------------------
# Basic Info
# -------------------------------------------------------
print("\n============================================================")
print("DATASET LOADED SUCCESSFULLY")
print("============================================================")
print(f"Shape    : {df.shape}")
print(f"Rows     : {df.shape[0]}")
print(f"Columns  : {df.shape[1]}")

print("\n--- Column Names ---")
for i, col in enumerate(df.columns.tolist()):
    print(f"  {i+1:2}. {col}")

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- First 5 rows ---")
print(df.head())

print("\n--- Basic Statistics ---")
print(df.describe())

# -------------------------------------------------------
# Missing Values
# -------------------------------------------------------
print("\n--- Missing Values ---")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing,
    'Missing Percentage': missing_pct
})
has_missing = missing_df[missing_df['Missing Count'] > 0]
if len(has_missing) > 0:
    print(has_missing)
else:
    print("No missing values found!")

# -------------------------------------------------------
# Class Distribution
# -------------------------------------------------------
TARGET_COL = 'label'

print(f"\n--- Target Column: '{TARGET_COL}' ---")
print(df[TARGET_COL].value_counts())
print(f"\nClass Distribution (%):")
print(df[TARGET_COL].value_counts(normalize=True) * 100)

# -------------------------------------------------------
# Plot 1: Class Distribution
# -------------------------------------------------------
plt.figure(figsize=(8, 5))
class_counts = df[TARGET_COL].value_counts()
colors = ['#2196F3', '#F44336', '#4CAF50', '#FF9800']
bars = plt.bar(range(len(class_counts)),
               class_counts.values,
               color=colors[:len(class_counts)],
               edgecolor='black')
plt.xticks(range(len(class_counts)), class_counts.index, rotation=45, ha='right')
plt.title('Class Distribution', fontsize=14)
plt.xlabel('Class')
plt.ylabel('Count')
for bar, count in zip(bars, class_counts.values):
    plt.text(bar.get_x() + bar.get_width()/2.,
             bar.get_height() + 10,
             f'{count:,}',
             ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('plots/step1_class_distribution.png', dpi=150)
plt.close()
print("\nSaved: plots/step1_class_distribution.png")

# -------------------------------------------------------
# Plot 2: Feature Distributions (numerical columns)
# -------------------------------------------------------
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print(f"\nNumerical columns ({len(numerical_cols)}): {numerical_cols}")

if len(numerical_cols) >= 4:
    plot_cols = numerical_cols[:12]
    rows = (len(plot_cols) + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(16, rows * 3))
    axes = axes.flatten()
    for i, col in enumerate(plot_cols):
        axes[i].hist(df[col].dropna(), bins=50,
                     color='steelblue', edgecolor='black', alpha=0.7)
        axes[i].set_title(col, fontsize=9)
        axes[i].set_xlabel('Value')
        axes[i].set_ylabel('Frequency')
    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle('Feature Distributions', fontsize=14)
    plt.tight_layout()
    plt.savefig('plots/step1_feature_distributions.png', dpi=150)
    plt.close()
    print("Saved: plots/step1_feature_distributions.png")

# -------------------------------------------------------
# Plot 3: Correlation Matrix
# -------------------------------------------------------
if len(numerical_cols) >= 2:
    plt.figure(figsize=(12, 8))
    corr_cols = numerical_cols[:15]
    corr_matrix = df[corr_cols].corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
                cmap='coolwarm', center=0, square=True,
                linewidths=0.5, cbar_kws={"shrink": .8})
    plt.title('Feature Correlation Matrix', fontsize=14)
    plt.tight_layout()
    plt.savefig('plots/step1_correlation_matrix.png', dpi=150)
    plt.close()
    print("Saved: plots/step1_correlation_matrix.png")

# -------------------------------------------------------
# Save combined dataset
# -------------------------------------------------------
df.to_csv('data/combined_dataset.csv', index=False)
print("\nSaved: data/combined_dataset.csv")

# -------------------------------------------------------
# Summary
# -------------------------------------------------------
print("\n============================================================")
print("STEP 1 COMPLETE!")
print("============================================================")
print(f"Total samples  : {len(df):,}")
print(f"Total features : {df.shape[1]}")
print(f"Label column   : {TARGET_COL}")
print(f"Classes        : {df[TARGET_COL].unique().tolist()}")
print("============================================================")