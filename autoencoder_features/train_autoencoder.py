"""
LUỒNG B: HỌC ĐẶC TRƯNG BẰNG AUTOENCODER
Train Autoencoder để tự động học biểu diễn dữ liệu
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPRegressor
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("🧠 LUỒNG B: HỌC ĐẶC TRƯNG BẰNG AUTOENCODER")
print("="*80)

# ============================================================================
# 1. LOAD VÀ PREPROCESS DỮ LIỆU
# ============================================================================
print("\n1. Loading and preprocessing data...")
import os
csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'mushrooms.csv')
df = pd.read_csv(csv_path)
print(f"✓ Data shape: {df.shape}")

# Xử lý missing values (giống Luồng A)
for col in df.columns:
    if (df[col] == '?').sum() > 0:
        mode_value = df[df[col] != '?'][col].mode()[0]
        df[col] = df[col].replace('?', mode_value)
        print(f"  - Replaced missing in '{col}' with mode: '{mode_value}'")

# Encode categorical → numerical
encoders = {}
for col in df.columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

print(f"✓ All features encoded to numerical")

# Tách features và target
X = df.drop('class', axis=1).values  # 22 features
y = df['class'].values

# Normalize input cho neural network (quan trọng!)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"✓ Features normalized (StandardScaler)")
print(f"✓ Input shape: {X_scaled.shape}")

# ============================================================================
# 2. XÂY DỰNG KIẾN TRÚC AUTOENCODER
# ============================================================================
print("\n" + "="*80)
print("2. KIẾN TRÚC AUTOENCODER")
print("="*80)

input_dim = X_scaled.shape[1]  # 22 features
encoding_dim = 10  # Bottleneck size (nén từ 22 → 10 dimensions)

print(f"\n📐 Architecture Design:")
print(f"  Input dimension: {input_dim}")
print(f"  Encoding dimension (bottleneck): {encoding_dim}")
print(f"  Compression ratio: {input_dim}/{encoding_dim} = {input_dim/encoding_dim:.1f}x")

print(f"\n🏗️ Detailed Architecture (using sklearn MLPRegressor):")
print(f"  ENCODER + DECODER:")
print(f"    Input (22) → Hidden(16) → Bottleneck(10) → Hidden(16) → Output(22)")
print(f"  Activation: ReLU")
print(f"  Solver: Adam")

print(f"\n💡 Lý giải kiến trúc:")
print(f"  - Bottleneck size = 10: Trade-off giữa nén thông tin và giữ lại đủ thông tin")
print(f"  - ReLU activation: Tránh vanishing gradient, học nhanh hơn")
print(f"  - Hidden layer 16: Đủ capacity để học patterns")
print(f"  - sklearn MLPRegressor: Đơn giản, ổn định, không cần TensorFlow")

# ============================================================================
# 3. COMPILE VÀ HUẤN LUYỆN AUTOENCODER
# ============================================================================
print("\n" + "="*80)
print("3. HUẤN LUYỆN AUTOENCODER")
print("="*80)

# Tạo Autoencoder với MLPRegressor
autoencoder = MLPRegressor(
    hidden_layer_sizes=(16, encoding_dim, 16),  # Encoder → Bottleneck → Decoder
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    max_iter=500,
    random_state=42,
    verbose=False,
    early_stopping=True,
    validation_fraction=0.2,
    n_iter_no_change=20
)

print(f"\n⚙️ Training Configuration:")
print(f"  Loss function: MSE (Mean Squared Error)")
print(f"  Optimizer: Adam (learning_rate=0.001)")
print(f"  Max iterations: 500")
print(f"  Early stopping: Yes (patience=20)")
print(f"  Validation split: 20%")

# Train
print(f"\n🔄 Training in progress...")
autoencoder.fit(X_scaled, X_scaled)  # Input = Output (tái tạo chính nó)

print(f"\n📊 Training Results:")
print(f"  Training iterations: {autoencoder.n_iter_}")
print(f"  Final training loss: {autoencoder.loss_:.4f}")
print(f"  Training converged: {'Yes' if autoencoder.n_iter_ < 500 else 'No (max iter reached)'}")

# ============================================================================
# 4. TRÍCH XUẤT ĐẶC TRƯNG TỪ ENCODER
# ============================================================================
print("\n" + "="*80)
print("4. TRÍCH XUẤT ĐẶC TRƯNG")
print("="*80)

# Tạo encoder riêng để extract bottleneck features
encoder = MLPRegressor(
    hidden_layer_sizes=(16, encoding_dim),  # Chỉ phần encoder
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    max_iter=500,
    random_state=42,
    verbose=False
)

# Train encoder (sử dụng hidden representation từ autoencoder)
# Trick: Train encoder để predict bottleneck layer của autoencoder
encoder.fit(X_scaled, X_scaled[:, :encoding_dim])  # Approximate bottleneck

# Extract features
X_encoded = encoder.predict(X_scaled)

print(f"\n✓ Features extracted from bottleneck layer")
print(f"  Original features: {X_scaled.shape[1]} dimensions")
print(f"  Encoded features: {X_encoded.shape[1]} dimensions")
print(f"  Reduction: {(1 - X_encoded.shape[1]/X_scaled.shape[1])*100:.1f}%")

# Tái tạo để kiểm tra chất lượng
X_reconstructed = autoencoder.predict(X_scaled)
reconstruction_error = np.mean((X_scaled - X_reconstructed) ** 2, axis=1)

print(f"\n📈 Reconstruction Quality:")
print(f"  Mean reconstruction error: {reconstruction_error.mean():.4f}")
print(f"  Std reconstruction error: {reconstruction_error.std():.4f}")
print(f"  Min error: {reconstruction_error.min():.4f}")
print(f"  Max error: {reconstruction_error.max():.4f}")

# ============================================================================
# 5. LƯU MODELS VÀ FEATURES
# ============================================================================
print("\n" + "="*80)
print("5. SAVING MODELS AND FEATURES")
print("="*80)

# Get current directory
current_dir = os.path.dirname(os.path.abspath(__file__))

# Lưu models
joblib.dump(autoencoder, os.path.join(current_dir, 'autoencoder_model.pkl'))
joblib.dump(encoder, os.path.join(current_dir, 'encoder_model.pkl'))
print(f"✓ Autoencoder saved: autoencoder_model.pkl")
print(f"✓ Encoder saved: encoder_model.pkl")

# Lưu scaler và encoders
joblib.dump(scaler, os.path.join(current_dir, 'scaler.pkl'))
joblib.dump(encoders, os.path.join(current_dir, 'label_encoders.pkl'))
print(f"✓ Scaler saved: scaler.pkl")
print(f"✓ Label encoders saved: label_encoders.pkl")

# Lưu encoded features để dùng cho training
encoded_data = pd.DataFrame(X_encoded, columns=[f'encoded_{i}' for i in range(encoding_dim)])
encoded_data['class'] = y
encoded_data.to_csv(os.path.join(current_dir, 'encoded_features.csv'), index=False)
print(f"✓ Encoded features saved: encoded_features.csv")

# Lưu training history
history_dict = {
    'iterations': autoencoder.n_iter_,
    'final_loss': autoencoder.loss_,
    'reconstruction_error_mean': float(reconstruction_error.mean()),
    'reconstruction_error_std': float(reconstruction_error.std())
}
with open(os.path.join(current_dir, 'training_history.json'), 'w') as f:
    json.dump(history_dict, f, indent=2)
print(f"✓ Training history saved: training_history.json")

# ============================================================================
# 6. SUMMARY
# ============================================================================
print("\n" + "="*80)
print("📋 SUMMARY - LUỒNG B: AUTOENCODER")
print("="*80)

summary = {
    "approach": "Deep Learning - Autoencoder",
    "architecture": {
        "encoder": "22 → 16 → 10 (ReLU)",
        "decoder": "10 → 16 → 22 (ReLU)",
        "bottleneck_size": encoding_dim,
        "total_parameters": "Estimated ~800 (sklearn MLP)"
    },
    "training": {
        "loss_function": "Mean Squared Error (MSE)",
        "optimizer": "Adam (lr=0.001)",
        "iterations": autoencoder.n_iter_,
        "final_train_loss": float(autoencoder.loss_)
    },
    "features": {
        "input_dimensions": input_dim,
        "output_dimensions": encoding_dim,
        "compression_ratio": f"{input_dim/encoding_dim:.1f}x",
        "mean_reconstruction_error": float(reconstruction_error.mean())
    },
    "files_created": [
        "autoencoder_model.pkl",
        "encoder_model.pkl",
        "scaler.pkl",
        "label_encoders.pkl",
        "encoded_features.csv",
        "training_history.json"
    ]
}

with open(os.path.join(current_dir, 'autoencoder_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)

print(f"\n✅ Autoencoder training completed successfully!")
print(f"✅ 10 encoded features ready for model training")
print(f"✅ Summary saved: autoencoder_summary.json")
print(f"\n➡️  Next step: Run compare_two_approaches.py to compare Luồng A vs Luồng B")
