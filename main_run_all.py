"""
=============================================================
MAIN RUNNER - Run All Steps in Sequence
=============================================================
Project: Lightweight Explainable Models for Network-Based IoT Malware Detection

HOW TO RUN:
-----------
Option 1: Run ALL steps at once
    python main_run_all.py

Option 2: Run individual steps
    python step1_data_loading.py
    python step2_preprocessing.py
    ... and so on

SETUP INSTRUCTIONS:
-------------------
1. Install required packages:
    pip install -r requirements.txt

2. Place your dataset file as:
    network_malware_dataset.csv
    (in the same folder as these scripts)

3. Change TARGET_COL in step2 if your label column has a different name.

DATASET:
--------
Network Malware Detection Connection Analysis Dataset
Base paper: Rana et al. (2024)
Download: https://www.researchgate.net/publication/381951668

=============================================================
"""

import subprocess
import sys
import os

steps = [
    ("Step 1", "step1_data_loading.py",       "Data Loading and Exploration"),
    ("Step 2", "step2_preprocessing.py",       "Data Preprocessing"),
    ("Step 3", "step3_imbalance_handling.py",  "Class Imbalance Handling (SMOTE)"),
    ("Step 4", "step4_feature_selection.py",   "Feature Selection"),
    ("Step 5", "step5_model_training.py",      "Model Training (LightGBM + Baselines)"),
    ("Step 6", "step6_evaluation.py",          "Evaluation & Visualization"),
    ("Step 7", "step7_shap_explainability.py", "SHAP Explainability"),
    ("Step 8", "step8_quantized_cnn.py",       "Quantized CNN (Optional)"),
    ("Step 9", "step9_edge_deployment.py",     "Edge Deployment Simulation"),
]

# Create necessary folders
for folder in ['plots', 'data', 'models', 'results']:
    os.makedirs(folder, exist_ok=True)

print("=" * 65)
print("   IoT Malware Detection - Full Pipeline")
print("=" * 65)
print()

for step_id, filename, description in steps:
    print(f"[{step_id}] {description}")
    print(f"         Running: {filename} ...")
    print("-" * 65)

    result = subprocess.run(
        [sys.executable, filename],
        capture_output=False,
        text=True
    )

    if result.returncode != 0:
        print(f"\n❌ ERROR in {step_id}: {filename}")
        print(f"   Return code: {result.returncode}")
        print(f"   Stopping pipeline. Fix the error and re-run.")
        break
    else:
        print(f"\n✓ {step_id} COMPLETE\n")

print("=" * 65)
print("PIPELINE COMPLETE")
print("=" * 65)
print("\nOutputs saved in:")
print("  plots/   - All visualization plots")
print("  data/    - Processed datasets")
print("  models/  - Trained model files")
print("  results/ - Metrics, tables, reports")
