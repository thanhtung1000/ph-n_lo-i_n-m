import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
import joblib
import os
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Đường dẫn file
CSV_FILE = 'data/mushrooms.csv'
MODEL_FILE = 'mushroom_model.pkl'
ENCODER_FILE = 'label_encoders.pkl'

def load_and_preprocess_data():
    """
    Load dữ liệu và xử lý các giá trị missing (?)
    """
    print("=" * 60)
    print("LOADING AND PREPROCESSING DATA")
    print("=" * 60)
    
    # Load dữ liệu
    df = pd.read_csv(CSV_FILE)
    print(f"✓ Loaded data shape: {df.shape}")
    print(f"✓ Columns: {list(df.columns)}")
    
    # Kiểm tra các giá trị missing (?)
    print(f"\nMissing values (?) in each column:")
    for col in df.columns:
        missing_count = (df[col] == '?').sum()
        if missing_count > 0:
            print(f"  - {col}: {missing_count} missing values")
    
    # Xử lý missing values (?) bằng mode (giá trị xuất hiện nhiều nhất)
    print(f"\nHandling missing values...")
    for col in df.columns:
        if (df[col] == '?').sum() > 0:
            # Tính mode cho cột đó
            mode_value = df[df[col] != '?'][col].mode()[0]
            print(f"  - Replacing {col} missing values with mode: '{mode_value}'")
            df[col] = df[col].replace('?', mode_value)
    
    # Kiểm tra sau xử lý
    missing_check = df.isin(['?']).sum().sum()
    print(f"\n✓ Missing values after handling: {missing_check}")
    
    return df

def encode_data(df, encoders=None):
    """
    Mã hóa các cột categorical thành numerical
    """
    print("\n" + "=" * 60)
    print("ENCODING CATEGORICAL DATA")
    print("=" * 60)
    
    df_encoded = df.copy()
    
    if encoders is None:
        encoders = {}
    
    for col in df_encoded.columns:
        if encoders is None or col not in encoders:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            encoders[col] = le
        else:
            df_encoded[col] = encoders[col].transform(df_encoded[col].astype(str))
    
    print(f"✓ All columns encoded successfully")
    print(f"✓ Data shape: {df_encoded.shape}")
    print(f"✓ Data types: {df_encoded.dtypes.unique()}")
    
    return df_encoded, encoders

def train_model(X_train, X_test, y_train, y_test):
    """
    Train XGBoost model với hyperparameters tối ưu để tránh overfit/underfit
    """
    print("\n" + "=" * 60)
    print("TRAINING XGBOOST MODEL")
    print("=" * 60)
    
    # Khởi tạo XGBoost với tham số tối ưu
    # Các tham số này được điều chỉnh để cân bằng bias-variance
    model = XGBClassifier(
        n_estimators=200,           # Số lượng trees
        max_depth=6,                # Độ sâu max (tránh overfit)
        learning_rate=0.05,         # Tỷ lệ học (nhỏ = chậm nhưng ổn định)
        subsample=0.8,              # Sampling dữ liệu (tránh overfit)
        colsample_bytree=0.8,       # Sampling features (tránh overfit)
        min_child_weight=1,         # Leaf node minimum samples
        gamma=1,                    # Regularization
        reg_alpha=0.5,              # L1 regularization
        reg_lambda=1.0,             # L2 regularization
        random_state=42,
        verbosity=1,
        n_jobs=-1
    )
    
    print("Training with optimized hyperparameters...")
    print("  - n_estimators: 200")
    print("  - max_depth: 6 (tránh overfit)")
    print("  - learning_rate: 0.05 (ổn định)")
    print("  - subsample: 0.8 (regularization)")
    print("  - colsample_bytree: 0.8 (regularization)")
    
    # Train model
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )
    
    return model

def evaluate_model(model, X_train, X_test, y_train, y_test):
    """
    Đánh giá mô hình
    """
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    # Dự đoán
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Accuracy
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    
    print(f"\n📊 ACCURACY SCORES:")
    print(f"  - Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    print(f"  - Testing Accuracy:  {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"\n📈 CROSS-VALIDATION (5-fold):")
    print(f"  - Scores: {[f'{s:.4f}' for s in cv_scores]}")
    print(f"  - Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    # Kiểm tra overfitting/underfitting
    diff = abs(train_accuracy - test_accuracy)
    print(f"\n🔍 OVERFITTING CHECK:")
    print(f"  - Difference (Train - Test): {diff:.4f}")
    if diff < 0.05:
        print(f"  - Status: ✓ GOOD - Model is well-balanced")
    elif diff < 0.10:
        print(f"  - Status: ⚠ WARNING - Slight overfitting detected")
    else:
        print(f"  - Status: ✗ ALERT - Significant overfitting detected")
    
    # Classification report
    print(f"\n📋 CLASSIFICATION REPORT (Test Set):")
    print(classification_report(y_test, y_test_pred, target_names=['Edible (e)', 'Poisonous (p)']))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    print(f"\n📊 CONFUSION MATRIX (Test Set):")
    print(f"                Predicted")
    print(f"                Edible  Poisonous")
    print(f"Actual Edible   {cm[0,0]:5d}   {cm[0,1]:5d}")
    print(f"       Poisonous {cm[1,0]:5d}   {cm[1,1]:5d}")
    
    return train_accuracy, test_accuracy, cm

def main():
    print("\n🍄 MUSHROOM CLASSIFICATION SYSTEM 🍄")
    print("Using XGBoost with Missing Value Handling")
    
    # Kiểm tra nếu model đã được train
    if os.path.exists(MODEL_FILE) and os.path.exists(ENCODER_FILE):
        
        model = joblib.load(MODEL_FILE)
        encoders = joblib.load(ENCODER_FILE)
        
        print(f"✓ Model loaded from: {MODEL_FILE}")
        print(f"✓ Encoders loaded from: {ENCODER_FILE}")
        
        # Load data để test
        df = load_and_preprocess_data()
        df_encoded, _ = encode_data(df, encoders)
        
        X = df_encoded.drop('class', axis=1)
        y = df_encoded['class']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print("\nEvaluating loaded model on test set...")
        train_acc, test_acc, cm = evaluate_model(model, X_train, X_test, y_train, y_test)
        
    else:
        print("\nNO EXISTING MODEL FOUND - TRAINING NEW MODEL")
        
        # 1. Load và preprocess dữ liệu
        df = load_and_preprocess_data()
        
        # 2. Encode dữ liệu
        df_encoded, encoders = encode_data(df)
        
        # 3. Chia dữ liệu
        print("\n" + "=" * 60)
        print("SPLITTING DATA")
        print("=" * 60)
        
        X = df_encoded.drop('class', axis=1)
        y = df_encoded['class']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"✓ Training set: {X_train.shape[0]} samples")
        print(f"✓ Testing set: {X_test.shape[0]} samples")
        print(f"✓ Features: {X_train.shape[1]}")
        print(f"✓ Class distribution (train):")
        print(f"  - Edible (0): {(y_train == 0).sum()} ({(y_train == 0).sum()/len(y_train)*100:.2f}%)")
        print(f"  - Poisonous (1): {(y_train == 1).sum()} ({(y_train == 1).sum()/len(y_train)*100:.2f}%)")
        
        # 4. Train model
        model = train_model(X_train, X_test, y_train, y_test)
        
        # 5. Đánh giá
        train_acc, test_acc, cm = evaluate_model(model, X_train, X_test, y_train, y_test)
        
        # 6. Lưu model
        print("\n" + "=" * 60)
        print("SAVING MODEL")
        print("=" * 60)
        
        joblib.dump(model, MODEL_FILE)
        joblib.dump(encoders, ENCODER_FILE)
        
        print(f"✓ Model saved to: {MODEL_FILE}")
        print(f"✓ Encoders saved to: {ENCODER_FILE}")
        print(f"✓ Model không cần train lại lần sau - chỉ cần load và sử dụng!")
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"✓ Model được tối ưu hóa để tránh overfitting/underfitting")
    print(f"✓ Missing values được xử lý bằng mode imputation")
    print(f"✓ Model được lưu và sẵn sàng sử dụng")
    print(f"✓ Chính xác cao: {test_acc*100:.2f}% trên test set")

if __name__ == "__main__":
    main()
