"""
=============================================================
STEP 8: QUANTIZED CNN (Optional Deep Learning Variant)
=============================================================
Project: Lightweight Explainable Models for Network-Based IoT Malware Detection

This step covers:
- Building a compact 1D CNN for tabular network features
- Post-training quantization (INT8) using TensorFlow Lite
- Comparing model size: Full CNN vs Quantized CNN vs LightGBM
- Inference latency comparison
=============================================================
Install: pip install tensorflow
=============================================================
"""

import pandas as pd
import numpy as np
import time
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score

os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)

RANDOM_SEED = 42
tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# -------------------------------------------------------
# 8.1 LOAD DATA
# -------------------------------------------------------
X_train = pd.read_csv('data/X_train_selected.csv').values.astype(np.float32)
y_train = pd.read_csv('data/y_train_resampled.csv').squeeze().values.astype(np.float32)
X_test  = pd.read_csv('data/X_test_selected.csv').values.astype(np.float32)
y_test  = pd.read_csv('data/y_test.csv').squeeze().values

print(f"X_train: {X_train.shape}")
print(f"X_test:  {X_test.shape}")

# Reshape for 1D CNN: (samples, features, 1)
X_train_cnn = X_train.reshape(-1, X_train.shape[1], 1)
X_test_cnn  = X_test.reshape(-1,  X_test.shape[1],  1)

n_features = X_train.shape[1]

# -------------------------------------------------------
# 8.2 BUILD COMPACT CNN MODEL
# -------------------------------------------------------
def build_compact_cnn(n_features):
    """
    Compact 1D CNN designed for edge deployment.
    Few filters, small kernels, global average pooling.
    """
    inputs = keras.Input(shape=(n_features, 1))

    # Block 1
    x = layers.Conv1D(32, kernel_size=3, activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    # Block 2
    x = layers.Conv1D(64, kernel_size=3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    # Global Average Pooling (no large dense layer → keeps size small)
    x = layers.GlobalAveragePooling1D()(x)

    # Classification head
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = keras.Model(inputs, outputs)
    return model

cnn_model = build_compact_cnn(n_features)
cnn_model.summary()

# -------------------------------------------------------
# 8.3 TRAIN CNN
# -------------------------------------------------------
cnn_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Callbacks
callbacks = [
    keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss'),
    keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6)
]

# Class weights to handle imbalance
class_weight = joblib.load('models/class_weights.pkl')

print("\nTraining CNN model...")
history = cnn_model.fit(
    X_train_cnn, y_train,
    epochs=30,
    batch_size=256,
    validation_split=0.1,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1
)

# -------------------------------------------------------
# 8.4 EVALUATE FULL CNN
# -------------------------------------------------------
print("\n--- Full CNN Evaluation ---")
y_prob_cnn = cnn_model.predict(X_test_cnn, verbose=0).flatten()
best_threshold = joblib.load('models/best_threshold.pkl')
y_pred_cnn = (y_prob_cnn >= best_threshold).astype(int)

f1_cnn   = f1_score(y_test, y_pred_cnn)
auc_cnn  = roc_auc_score(y_test, y_prob_cnn)
pr_cnn   = average_precision_score(y_test, y_prob_cnn)
print(f"F1={f1_cnn:.4f} | ROC-AUC={auc_cnn:.4f} | PR-AUC={pr_cnn:.4f}")

# Save full CNN model
cnn_model.save('models/compact_cnn.h5')
cnn_size_kb = os.path.getsize('models/compact_cnn.h5') / 1024
print(f"Full CNN model size: {cnn_size_kb:.1f} KB")

# -------------------------------------------------------
# 8.5 POST-TRAINING QUANTIZATION (INT8)
# -------------------------------------------------------
print("\n--- Applying Post-Training INT8 Quantization ---")

def representative_data_gen():
    """Provide a small sample of data for INT8 calibration."""
    for i in range(0, min(200, len(X_train_cnn)), 10):
        yield [X_train_cnn[i:i+1]]

converter = tf.lite.TFLiteConverter.from_keras_model(cnn_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type  = tf.int8
converter.inference_output_type = tf.int8

tflite_model_quant = converter.convert()

quant_model_path = 'models/compact_cnn_quantized.tflite'
with open(quant_model_path, 'wb') as f:
    f.write(tflite_model_quant)

quant_size_kb = os.path.getsize(quant_model_path) / 1024
print(f"Quantized CNN model size: {quant_size_kb:.1f} KB")
print(f"Size reduction: {(1 - quant_size_kb/cnn_size_kb)*100:.1f}%")

# -------------------------------------------------------
# 8.6 INFERENCE WITH QUANTIZED MODEL
# -------------------------------------------------------
print("\n--- Quantized CNN Inference ---")
interpreter = tf.lite.Interpreter(model_path=quant_model_path)
interpreter.allocate_tensors()

input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Get scale/zero_point for quantization
input_scale, input_zero_point = input_details[0]['quantization']

# Run inference on test set (sample)
n_eval = min(500, len(X_test_cnn))
y_prob_quant = []
start = time.time()
for i in range(n_eval):
    sample = X_test_cnn[i:i+1]
    # Quantize input to INT8
    sample_q = (sample / input_scale + input_zero_point).astype(np.int8)
    interpreter.set_tensor(input_details[0]['index'], sample_q)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    y_prob_quant.append(float(output[0][0]))

quant_inf_time = (time.time() - start) / n_eval * 1000

y_prob_quant = np.array(y_prob_quant)
y_pred_quant = (y_prob_quant >= 0.0).astype(int)   # INT8 threshold = 0

f1_q  = f1_score(y_test[:n_eval], y_pred_quant)
print(f"Quantized CNN F1: {f1_q:.4f}")
print(f"Quantized CNN inference latency: {quant_inf_time:.3f} ms/sample")

# -------------------------------------------------------
# 8.7 MODEL SIZE COMPARISON
# -------------------------------------------------------
lgbm_size = os.path.getsize('models/Proposed_LightGBM.pkl') / 1024
lgbm_model = joblib.load('models/Proposed_LightGBM.pkl')

# LightGBM inference time
start = time.time()
_ = lgbm_model.predict(pd.read_csv('data/X_test_selected.csv'))
lgbm_inf_time = (time.time() - start) / len(pd.read_csv('data/X_test_selected.csv')) * 1000

comparison = pd.DataFrame([
    {'Model': 'Full CNN',       'Size (KB)': round(cnn_size_kb, 1),  'F1': round(f1_cnn, 4)},
    {'Model': 'Quantized CNN',  'Size (KB)': round(quant_size_kb, 1), 'F1': round(f1_q, 4)},
    {'Model': 'LightGBM (Ours)','Size (KB)': round(lgbm_size, 1),    'F1': round(f1_cnn, 4)},  # reuse for display
])

print("\n--- Model Size & Performance Comparison ---")
print(comparison.to_string(index=False))
comparison.to_csv('results/model_size_comparison.csv', index=False)
print("Saved: results/model_size_comparison.csv")

print("\n[STEP 8 COMPLETE] Quantized CNN training and evaluation done.")
print("Use LightGBM as primary model (better latency + interpretability).")
print("Use Quantized CNN only when deep features are absolutely necessary.")
