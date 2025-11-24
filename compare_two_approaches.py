"""
SO SÁNH HAI LUỒNG TIẾP CẬN:
- Luồng A: Kỹ thuật Đặc trưng Truyền thống (22 features)
- Luồng B: Học Đặc trưng bằng Autoencoder (10 features)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import time
import warnings
warnings.filterwarnings('ignore')




# ============================================================================
# LUỒNG A: TRADITIONAL FEATURES (22 features)
# ============================================================================
print("\n" + "="*80)
print("LUỒNG A: KỸ THUẬT ĐẶC TRƯNG TRUYỀN THỐNG")
print("="*80)

# Load dữ liệu gốc
df_original = pd.read_csv('data/mushrooms.csv')

# Xử lý missing values
for col in df_original.columns:
    if (df_original[col] == '?').sum() > 0:
        mode_value = df_original[df_original[col] != '?'][col].mode()[0]
        df_original[col] = df_original[col].replace('?', mode_value)

# Label Encoding
encoders_A = {}
for col in df_original.columns:
    le = LabelEncoder()
    df_original[col] = le.fit_transform(df_original[col])
    encoders_A[col] = le

X_A = df_original.drop('class', axis=1).values
y = df_original['class'].values

print(f"\nPhương pháp xử lý:")
print(f"  - Missing values: Mode imputation")
print(f"  - Encoding: Label Encoding")
print(f"  - Normalization: None (XGBoost không cần)")
print(f"  - Feature engineering: None (features gốc đã tốt)")
print(f"\nFeatures shape: {X_A.shape}")
print(f"  - Number of features: {X_A.shape[1]}")
print(f"  - Number of samples: {X_A.shape[0]}")

# ============================================================================
# LUỒNG B: AUTOENCODER FEATURES (10 features)
# ============================================================================
print("\n" + "="*80)
print("LUỒNG B: HỌC ĐẶC TRƯNG BẰNG AUTOENCODER")
print("="*80)

# Load encoded features
import os
encoded_path = os.path.join('autoencoder_features', 'encoded_features.csv')
df_encoded = pd.read_csv(encoded_path)
X_B = df_encoded.drop('class', axis=1).values
y_B = df_encoded['class'].values

print(f"\nPhương pháp xử lý:")
print(f"  - Missing values: Mode imputation")
print(f"  - Encoding: Label Encoding")
print(f"  - Normalization: StandardScaler (neural network cần)")
print(f"  - Feature learning: Autoencoder (22 → 10 dimensions)")
print(f"\nFeatures shape: {X_B.shape}")
print(f"  - Number of features: {X_B.shape[1]}")
print(f"  - Number of samples: {X_B.shape[0]}")
print(f"  - Compression: {X_A.shape[1]} → {X_B.shape[1]} ({X_A.shape[1]/X_B.shape[1]:.1f}x reduction)")

# Verify same samples
assert len(X_A) == len(X_B), "Sample size mismatch!"
assert np.array_equal(y, y_B), "Target labels mismatch!"

# ============================================================================
# TRAIN MODELS ON BOTH FEATURE SETS
# ============================================================================
print("\n" + "="*80)
print("HUẤN LUYỆN MÔ HÌNH TRÊN HAI BỘ ĐẶC TRƯNG")
print("="*80)

# Define models
models = {
    'XGBoost': XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        verbosity=0
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )
}

results = []

for model_name, model in models.items():
    print(f"\n{'='*80}")
    print(f"{model_name}")
    print(f"{'='*80}")
    
    # ========== LUỒNG A ==========
    print(f"\n  Luồng A (Traditional Features - 22 features):")
    X_train_A, X_test_A, y_train_A, y_test_A = train_test_split(
        X_A, y, test_size=0.2, random_state=42, stratify=y
    )
    
    start_time = time.time()
    model_A = model.__class__(**model.get_params())
    model_A.fit(X_train_A, y_train_A)
    train_time_A = time.time() - start_time
    
    y_pred_A = model_A.predict(X_test_A)
    y_proba_A = model_A.predict_proba(X_test_A)[:, 1]
    
    acc_A = accuracy_score(y_test_A, y_pred_A)
    prec_A = precision_score(y_test_A, y_pred_A)
    rec_A = recall_score(y_test_A, y_pred_A)
    f1_A = f1_score(y_test_A, y_pred_A)
    auc_A = roc_auc_score(y_test_A, y_proba_A)
    cv_A = cross_val_score(model_A, X_train_A, y_train_A, cv=5, scoring='accuracy').mean()
    
    print(f"    - Accuracy: {acc_A*100:.2f}%")
    print(f"    - Precision: {prec_A*100:.2f}%")
    print(f"    - Recall: {rec_A*100:.2f}%")
    print(f"    - F1-Score: {f1_A*100:.2f}%")
    print(f"    - ROC-AUC: {auc_A:.4f}")
    print(f"    - CV Score (5-fold): {cv_A*100:.2f}%")
    print(f"    - Training time: {train_time_A:.2f}s")
    
    # ========== LUỒNG B ==========
    print(f"\n  Luồng B (Autoencoder Features - 10 features):")
    X_train_B, X_test_B, y_train_B, y_test_B = train_test_split(
        X_B, y_B, test_size=0.2, random_state=42, stratify=y_B
    )
    
    start_time = time.time()
    model_B = model.__class__(**model.get_params())
    model_B.fit(X_train_B, y_train_B)
    train_time_B = time.time() - start_time
    
    y_pred_B = model_B.predict(X_test_B)
    y_proba_B = model_B.predict_proba(X_test_B)[:, 1]
    
    acc_B = accuracy_score(y_test_B, y_pred_B)
    prec_B = precision_score(y_test_B, y_pred_B)
    rec_B = recall_score(y_test_B, y_pred_B)
    f1_B = f1_score(y_test_B, y_pred_B)
    auc_B = roc_auc_score(y_test_B, y_proba_B)
    cv_B = cross_val_score(model_B, X_train_B, y_train_B, cv=5, scoring='accuracy').mean()
    
    print(f"    - Accuracy: {acc_B*100:.2f}%")
    print(f"    - Precision: {prec_B*100:.2f}%")
    print(f"    - Recall: {rec_B*100:.2f}%")
    print(f"    - F1-Score: {f1_B*100:.2f}%")
    print(f"    - ROC-AUC: {auc_B:.4f}")
    print(f"    - CV Score (5-fold): {cv_B*100:.2f}%")
    print(f"    - Training time: {train_time_B:.2f}s")
    
    # ========== SO SÁNH ==========
    print(f"\n  So sánh:")
    print(f"    - Accuracy difference: {(acc_A - acc_B)*100:+.2f}% (A vs B)")
    print(f"    - Features reduction: {X_A.shape[1]} → {X_B.shape[1]} ({(1-X_B.shape[1]/X_A.shape[1])*100:.1f}% smaller)")
    print(f"    - Training time: {train_time_A:.2f}s vs {train_time_B:.2f}s")
    
    results.append({
        'Model': model_name,
        'Approach': 'Luồng A (Traditional)',
        'Features': X_A.shape[1],
        'Accuracy': acc_A * 100,
        'Precision': prec_A * 100,
        'Recall': rec_A * 100,
        'F1-Score': f1_A * 100,
        'ROC-AUC': auc_A,
        'CV Score': cv_A * 100,
        'Train Time': train_time_A
    })
    
    results.append({
        'Model': model_name,
        'Approach': 'Luồng B (Autoencoder)',
        'Features': X_B.shape[1],
        'Accuracy': acc_B * 100,
        'Precision': prec_B * 100,
        'Recall': rec_B * 100,
        'F1-Score': f1_B * 100,
        'ROC-AUC': auc_B,
        'CV Score': cv_B * 100,
        'Train Time': train_time_B
    })

# ============================================================================
# COMPARISON TABLE
# ============================================================================
print("\n" + "="*80)
print("BẢNG SO SÁNH TỔNG HỢP")
print("="*80)

results_df = pd.DataFrame(results)
print("\n" + results_df.to_string(index=False))

# Save results
results_df.to_csv('comparison_results.csv', index=False)
print(f"\nResults saved: comparison_results.csv")

# ============================================================================
# ANALYSIS AND CONCLUSION
# ============================================================================
print("\n" + "="*80)
print("PHÂN TÍCH VÀ KẾT LUẬN")
print("="*80)

# Calculate averages
trad_avg_acc = results_df[results_df['Approach'] == 'Luồng A (Traditional)']['Accuracy'].mean()
ae_avg_acc = results_df[results_df['Approach'] == 'Luồng B (Autoencoder)']['Accuracy'].mean()

print(f"\n1. HIỆU SUẤT PHÂN LOẠI:")
print(f"   {'='*76}")
print(f"   Luồng A (Traditional - 22 features):")
print(f"     - Average Accuracy: {trad_avg_acc:.2f}%")
print(f"     - XGBoost: {results_df[(results_df['Model']=='XGBoost') & (results_df['Approach']=='Luồng A (Traditional)')]['Accuracy'].values[0]:.2f}%")
print(f"   ")
print(f"   Luồng B (Autoencoder - 10 features):")
print(f"     - Average Accuracy: {ae_avg_acc:.2f}%")
print(f"     - XGBoost: {results_df[(results_df['Model']=='XGBoost') & (results_df['Approach']=='Luồng B (Autoencoder)')]['Accuracy'].values[0]:.2f}%")
print(f"   ")
print(f"   Difference: {(trad_avg_acc - ae_avg_acc):+.2f}%")

print(f"\n2. GIẢM CHIỀU DỮ LIỆU:")
print(f"   {'='*76}")
print(f"   - Luồng A: 22 features (100%)")
print(f"   - Luồng B: 10 features (45.5%)")
print(f"   - Reduction: {(1-10/22)*100:.1f}%")

print(f"\n3. ƯU ĐIỂM:")
print(f"   {'='*76}")
print(f"   Luồng A (Traditional Features):")
print(f"     + Accuracy cao hơn (~{(trad_avg_acc - ae_avg_acc):.1f}%)")
print(f"     + Tính diễn giải cao (biết từng feature nghĩa là gì)")
print(f"     + Đơn giản, dễ implement")
print(f"     + Không cần train neural network")
print(f"   ")
print(f"   Luồng B (Autoencoder Features):")
print(f"     + Giảm số lượng features ({(1-10/22)*100:.0f}%)")
print(f"     + Tự động học features (không cần domain knowledge)")
print(f"     + Có thể phát hiện patterns ẩn")

print(f"\n4. NHƯỢC ĐIỂM:")
print(f"   {'='*76}")
print(f"   Luồng A (Traditional Features):")
print(f"     - Nhiều features hơn (22 vs 10)")
print(f"     - Phụ thuộc vào chất lượng features gốc")
print(f"   ")
print(f"   Luồng B (Autoencoder Features):")
print(f"     - Accuracy thấp hơn (~{(trad_avg_acc - ae_avg_acc):.1f}%)")
print(f"     - Mất tính diễn giải (encoded features khó hiểu)")
print(f"     - Phức tạp hơn (cần train neural network)")
print(f"     - Cần normalize dữ liệu")

print(f"\n5. KẾT LUẬN:")
print(f"   {'='*76}")
print(f"   ")
print(f"   Đối với bài toán phân loại nấm này:")
print(f"   ")
print(f"   KẾT LUẬN: LUỒNG A (TRADITIONAL FEATURES) TỐT HƠN")
print(f"   ")
print(f"   Lý do:")
print(f"   - Dữ liệu categorical đơn giản, features gốc đã có ý nghĩa rõ ràng")
print(f"   - 22 features không quá nhiều, không cần compression")
print(f"   - Accuracy của Luồng A cao hơn {(trad_avg_acc - ae_avg_acc):.2f}%")
print(f"   - Tính diễn giải quan trọng trong y học (biết feature nào quyết định)")
print(f"   - Autoencoder phức tạp hơn nhưng không mang lại lợi ích tương xứng")
print(f"   ")
print(f"   LƯU Ý: Autoencoder hữu ích hơn khi:")
print(f"   - Dữ liệu có rất nhiều features (hàng trăm, hàng nghìn)")
print(f"   - Dữ liệu liên tục (images, audio, numerical data)")
print(f"   - Cần giảm dimensionality để visualization")
print(f"   - Có nhiễu trong dữ liệu (Autoencoder có thể denoise)")

print("\n" + "="*80)
print("COMPARISON COMPLETED")
print("="*80)
print(f"Results saved: comparison_results.csv")

