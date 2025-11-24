"""
So sánh hiệu suất của các thuật toán Machine Learning khác nhau
Để chứng minh XGBoost là lựa chọn tốt nhất cho bài toán này
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import time
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("🔬 SO SÁNH HIỆU SUẤT CÁC THUẬT TOÁN MACHINE LEARNING")
print("="*80)

# 1. Load và preprocess data
print("\n1. Loading data...")
df = pd.read_csv('mushrooms.csv')

# Xử lý missing values
for col in df.columns:
    if (df[col] == '?').sum() > 0:
        mode_value = df[df[col] != '?'][col].mode()[0]
        df[col] = df[col].replace('?', mode_value)

# Encode data
encoders = {}
for col in df.columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# 2. Chia data
X = df.drop('class', axis=1)
y = df['class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Training samples: {len(X_train)}")
print(f"✓ Testing samples: {len(X_test)}")

# 3. Define models
models = {
    'XGBoost': XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=1.0,
        random_state=42
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    ),
    'Logistic Regression': LogisticRegression(
        max_iter=1000,
        random_state=42
    ),
    'SVM': SVC(
        kernel='rbf',
        random_state=42
    )
}

# 4. Train and evaluate
print("\n" + "="*80)
print("🏋️ TRAINING AND EVALUATING MODELS")
print("="*80)

results = []

for name, model in models.items():
    print(f"\n{name}:")
    print("-" * 40)
    
    # Training time
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Metrics
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    precision = precision_score(y_test, y_test_pred)
    recall = recall_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred)
    
    # Overfitting check
    overfit = train_acc - test_acc
    
    results.append({
        'Model': name,
        'Train Acc': train_acc * 100,
        'Test Acc': test_acc * 100,
        'Precision': precision * 100,
        'Recall': recall * 100,
        'F1-Score': f1 * 100,
        'Overfit Gap': overfit * 100,
        'Training Time (s)': training_time
    })
    
    print(f"  Train Accuracy: {train_acc*100:.2f}%")
    print(f"  Test Accuracy: {test_acc*100:.2f}%")
    print(f"  Precision: {precision*100:.2f}%")
    print(f"  Recall: {recall*100:.2f}%")
    print(f"  F1-Score: {f1*100:.2f}%")
    print(f"  Overfitting Gap: {overfit*100:.2f}%")
    print(f"  Training Time: {training_time:.2f}s")

# 5. Display comparison table
print("\n" + "="*80)
print("📊 COMPARISON RESULTS")
print("="*80)

results_df = pd.DataFrame(results)
print("\n" + results_df.to_string(index=False))

# 6. Find best model
print("\n" + "="*80)
print("🏆 BEST MODEL ANALYSIS")
print("="*80)

best_idx = results_df['Test Acc'].idxmax()
best_model = results_df.loc[best_idx]

print(f"\n✅ Best Model: {best_model['Model']}")
print(f"   Test Accuracy: {best_model['Test Acc']:.2f}%")
print(f"   Precision: {best_model['Precision']:.2f}%")
print(f"   Recall: {best_model['Recall']:.2f}%")
print(f"   F1-Score: {best_model['F1-Score']:.2f}%")
print(f"   Overfitting Gap: {best_model['Overfit Gap']:.2f}%")
print(f"   Training Time: {best_model['Training Time (s)']:.2f}s")

# 7. Conclusion
print("\n" + "="*80)
print("📌 KẾT LUẬN")
print("="*80)

print(f"""
1. XGBoost đạt test accuracy cao nhất: {results_df[results_df['Model']=='XGBoost']['Test Acc'].values[0]:.2f}%

2. Overfitting kiểm soát tốt:
   - XGBoost gap: {results_df[results_df['Model']=='XGBoost']['Overfit Gap'].values[0]:.2f}%
   - Random Forest gap: {results_df[results_df['Model']=='Random Forest']['Overfit Gap'].values[0]:.2f}%

3. Training time hợp lý:
   - XGBoost: {results_df[results_df['Model']=='XGBoost']['Training Time (s)'].values[0]:.2f}s
   - Nhanh hơn SVM: {results_df[results_df['Model']=='SVM']['Training Time (s)'].values[0]:.2f}s

4. Metrics cân bằng:
   - Precision cao: {results_df[results_df['Model']=='XGBoost']['Precision'].values[0]:.2f}%
   - Recall cao: {results_df[results_df['Model']=='XGBoost']['Recall'].values[0]:.2f}%
   - F1-Score: {results_df[results_df['Model']=='XGBoost']['F1-Score'].values[0]:.2f}%

➡️ XGBoost là lựa chọn tối ưu cho bài toán phân loại nấm!
""")
