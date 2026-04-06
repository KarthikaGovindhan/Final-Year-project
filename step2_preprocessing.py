import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

# -------------------------------------------------------
# Load combined dataset (from Step 1)
# -------------------------------------------------------
print("Loading combined dataset...")
df = pd.read_csv('data/combined_dataset.csv')
print(f"Loaded shape: {df.shape}")

# -------------------------------------------------------
# Convert Label to Binary (Malicious=1, Benign=0)
# -------------------------------------------------------
df['label'] = df['label'].str.strip()
df['label_binary'] = df['label'].apply(lambda x: 0 if x == 'Benign' else 1)

print("\n--- Binary Label Distribution ---")
print(f"Benign  (0): {(df['label_binary']==0).sum():,}")
print(f"Malware (1): {(df['label_binary']==1).sum():,}")

# -------------------------------------------------------
# Drop unnecessary columns
# -------------------------------------------------------
DROP_COLS = ['ts', 'uid', 'id.orig_h', 'id.resp_h',
             'tunnel_parents', 'label', 'detailed-label']
existing_drop = [c for c in DROP_COLS if c in df.columns]
df.drop(columns=existing_drop, inplace=True)
print(f"\nDropped columns: {existing_drop}")
print(f"Remaining shape: {df.shape}")

# -------------------------------------------------------
# Handle '-' values → replace with NaN → fill with 0
# -------------------------------------------------------
print("\n--- Handling missing/dash values ---")
# Replace '-' with NaN
df.replace('-', np.nan, inplace=True)
df.replace('(empty)', np.nan, inplace=True)

# Convert object columns to numeric
obj_cols = df.select_dtypes(include=['object']).columns.tolist()
if 'label_binary' in obj_cols:
    obj_cols.remove('label_binary')

print(f"Converting columns: {obj_cols}")
for col in obj_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Fill NaN with 0 instead of dropping rows
df.fillna(0, inplace=True)
print(f"After fillna(0) shape: {df.shape}")

# -------------------------------------------------------
# Remove duplicates
# -------------------------------------------------------
before = len(df)
df.drop_duplicates(inplace=True)
print(f"\nDuplicates removed: {before - len(df)}")
print(f"Clean shape: {df.shape}")

# -------------------------------------------------------
# Handle infinite values
# -------------------------------------------------------
df.replace([np.inf, -np.inf], 0, inplace=True)

# -------------------------------------------------------
# Separate Features and Target
# -------------------------------------------------------
X = df.drop(columns=['label_binary'])
y = df['label_binary']

print(f"\nFeatures (X): {X.shape}")
print(f"Target   (y): {y.shape}")
print(f"\nFeature names:")
for i, col in enumerate(X.columns.tolist()):
    print(f"  {i+1:2}. {col}")

# -------------------------------------------------------
# Train Test Split
# -------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(f"\nTrain: {X_train.shape} | Benign: {(y_train==0).sum():,} | Malware: {(y_train==1).sum():,}")
print(f"Test : {X_test.shape}  | Benign: {(y_test==0).sum():,}  | Malware: {(y_test==1).sum():,}")

# -------------------------------------------------------
# Feature Scaling
# -------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_scaled  = pd.DataFrame(X_test_scaled,  columns=X.columns)

print(f"\nScaling done!")

# -------------------------------------------------------
# Save everything
# -------------------------------------------------------
X_train_scaled.to_csv('data/X_train.csv', index=False)
X_test_scaled.to_csv('data/X_test.csv',   index=False)
y_train.to_csv('data/y_train.csv',         index=False)
y_test.to_csv('data/y_test.csv',           index=False)

joblib.dump(scaler,            'models/scaler.pkl')
joblib.dump(X.columns.tolist(),'models/feature_names.pkl')

print("\nSaved:")
print("  data/X_train.csv")
print("  data/X_test.csv")
print("  data/y_train.csv")
print("  data/y_test.csv")
print("  models/scaler.pkl")

print("\n============================================================")
print("STEP 2 COMPLETE!")
print("============================================================")
print(f"Train samples : {len(X_train_scaled):,}")
print(f"Test  samples : {len(X_test_scaled):,}")
print(f"Features      : {len(X.columns)}")
print(f"Benign  (0)   : {(y==0).sum():,}")
print(f"Malware (1)   : {(y==1).sum():,}")
print("============================================================")