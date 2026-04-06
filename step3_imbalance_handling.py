import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
from sklearn.utils.class_weight import compute_class_weight
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('plots', exist_ok=True)
os.makedirs('data', exist_ok=True)

# -------------------------------------------------------
# Load data
# -------------------------------------------------------
X_train = pd.read_csv('data/X_train.csv')
y_train = pd.read_csv('data/y_train.csv').squeeze()

print(f"Before resampling:")
counter = Counter(y_train)
print(f"  Shape: {X_train.shape}")
print(f"  Benign  (0): {counter[0]:,}")
print(f"  Malware (1): {counter[1]:,}")
print(f"  Imbalance ratio: 1:{counter[1]//counter[0]:.0f}")

# -------------------------------------------------------
# Plot Before
# -------------------------------------------------------
def plot_distribution(counter_before, counter_after, filename):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels = ['Benign (0)', 'Malware (1)']
    colors = ['#2196F3', '#F44336']

    axes[0].bar(labels,
                [counter_before[0], counter_before[1]],
                color=colors, edgecolor='black')
    axes[0].set_title('Before Resampling', fontsize=13)
    axes[0].set_ylabel('Count')
    for i, v in enumerate([counter_before[0], counter_before[1]]):
        axes[0].text(i, v + 100, f'{v:,}', ha='center', fontweight='bold')

    axes[1].bar(labels,
                [counter_after[0], counter_after[1]],
                color=colors, edgecolor='black')
    axes[1].set_title('After Resampling', fontsize=13)
    axes[1].set_ylabel('Count')
    for i, v in enumerate([counter_after[0], counter_after[1]]):
        axes[1].text(i, v + 100, f'{v:,}', ha='center', fontweight='bold')

    plt.suptitle('Class Distribution: Before vs After', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'plots/{filename}', dpi=150)
    plt.close()
    print(f"Saved: plots/{filename}")

# -------------------------------------------------------
# SMOTE
# -------------------------------------------------------
print("\n--- Applying SMOTE ---")
smote = SMOTE(
    sampling_strategy='minority',
    k_neighbors=5,
    random_state=42
)
X_smote, y_smote = smote.fit_resample(X_train, y_train)
counter_smote = Counter(y_smote)
print(f"After SMOTE:")
print(f"  Benign  (0): {counter_smote[0]:,}")
print(f"  Malware (1): {counter_smote[1]:,}")

plot_distribution(counter, counter_smote, 'step3_smote.png')

# -------------------------------------------------------
# SMOTETomek (Recommended)
# -------------------------------------------------------
print("\n--- Applying SMOTETomek (Recommended) ---")
smote_tomek = SMOTETomek(
    smote=SMOTE(k_neighbors=5, random_state=42),
    random_state=42
)
X_resampled, y_resampled = smote_tomek.fit_resample(X_train, y_train)
counter_final = Counter(y_resampled)
print(f"After SMOTETomek:")
print(f"  Benign  (0): {counter_final[0]:,}")
print(f"  Malware (1): {counter_final[1]:,}")

plot_distribution(counter, counter_final, 'step3_smotetomek.png')

# -------------------------------------------------------
# Class Weights
# -------------------------------------------------------
classes = np.unique(y_train)
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=y_train
)
class_weight_dict = dict(zip(classes.astype(int), class_weights))
print(f"\n--- Class Weights ---")
print(f"  Benign  (0): {class_weight_dict[0]:.4f}")
print(f"  Malware (1): {class_weight_dict[1]:.4f}")

joblib.dump(class_weight_dict, 'models/class_weights.pkl')
print("Saved: models/class_weights.pkl")

# -------------------------------------------------------
# Save Resampled Data
# -------------------------------------------------------
X_resampled_df = pd.DataFrame(X_resampled, columns=X_train.columns)
y_resampled_s  = pd.Series(y_resampled, name='label_binary')

X_resampled_df.to_csv('data/X_train_resampled.csv', index=False)
y_resampled_s.to_csv('data/y_train_resampled.csv',  index=False)

print("\nSaved:")
print("  data/X_train_resampled.csv")
print("  data/y_train_resampled.csv")

# -------------------------------------------------------
# Summary
# -------------------------------------------------------
print("\n============================================================")
print("STEP 3 COMPLETE!")
print("============================================================")
print(f"{'Method':<20} {'Benign':>10} {'Malware':>10} {'Total':>10}")
print("-"*52)
print(f"{'Original':<20} {counter[0]:>10,} {counter[1]:>10,} {sum(counter.values()):>10,}")
print(f"{'After SMOTE':<20} {counter_smote[0]:>10,} {counter_smote[1]:>10,} {sum(counter_smote.values()):>10,}")
print(f"{'After SMOTETomek':<20} {counter_final[0]:>10,} {counter_final[1]:>10,} {sum(counter_final.values()):>10,}")
print("============================================================")