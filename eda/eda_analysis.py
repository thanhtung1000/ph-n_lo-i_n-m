"""
EXPLORATORY DATA ANALYSIS (EDA) - MUSHROOM DATASET
===================================================
Phân tích khám phá dữ liệu chi tiết theo yêu cầu đề tài
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

print("="*80)
print(" "*20 + "EXPLORATORY DATA ANALYSIS (EDA)")
print(" "*25 + "MUSHROOM DATASET")
print("="*80)

# ============================================================================
# 1. KIỂM TRA CẤU TRÚC DỮ LIỆU
# ============================================================================
print("\n" + "="*80)
print("1. KIỂM TRA CẤU TRÚC DỮ LIỆU")
print("="*80)

# Fix path to data folder
import os
csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'mushrooms.csv')
df = pd.read_csv(csv_path)

print(f"\n📊 Thông tin tổng quan:")
print(f"   • Số lượng mẫu (rows):     {df.shape[0]:,}")
print(f"   • Số lượng đặc trưng (cols): {df.shape[1]}")
print(f"   • Số features:             {df.shape[1] - 1} (không tính target)")
print(f"   • Target variable:         'class'")

print(f"\n📋 Danh sách các cột:")
for i, col in enumerate(df.columns, 1):
    print(f"   {i:2d}. {col:30s} - {df[col].dtype}")

print(f"\n💾 Kích thước dataset:")
memory_usage = df.memory_usage(deep=True).sum() / 1024 / 1024
print(f"   • Memory usage: {memory_usage:.2f} MB")

print(f"\n🔍 Thông tin chi tiết:")
print(df.info())

# ============================================================================
# 2. PHÂN TÍCH ĐẶC TRƯNG MỤC TIÊU (TARGET VARIABLE)
# ============================================================================
print("\n" + "="*80)
print("2. PHÂN TÍCH ĐẶC TRƯNG MỤC TIÊU (TARGET VARIABLE)")
print("="*80)

print(f"\n📊 Target Variable: 'class' (Edible/Poisonous)")

# Value counts
target_counts = df['class'].value_counts()
target_pct = df['class'].value_counts(normalize=True) * 100

print(f"\n   Phân bố class:")
for cls, count in target_counts.items():
    class_name = "Edible (ăn được)" if cls == 'e' else "Poisonous (độc)"
    pct = target_pct[cls]
    print(f"   • {cls} - {class_name:20s}: {count:5,} samples ({pct:5.2f}%)")

# Imbalance ratio
ratio = max(target_counts) / min(target_counts)
print(f"\n   📈 Imbalance Ratio: {ratio:.4f}:1")

if ratio < 1.5:
    print(f"   ✅ Status: BALANCED - Không cần xử lý imbalance")
elif ratio < 3:
    print(f"   ⚠️  Status: SLIGHTLY IMBALANCED - Nên dùng stratified sampling")
else:
    print(f"   ❌ Status: SEVERELY IMBALANCED - Cần SMOTE/oversampling")

# Trực quan hóa
print(f"\n   📊 Biểu đồ phân bố (ASCII):")
max_bar = 50
for cls, count in target_counts.items():
    class_name = "Edible" if cls == 'e' else "Poisonous"
    bar_length = int(count / df.shape[0] * max_bar)
    print(f"   {class_name:10s} [{count:4,}] {'█' * bar_length} {target_pct[cls]:.2f}%")

# ============================================================================
# 3. PHÂN TÍCH CÁC ĐẶC TRƯNG RIÊNG LẺ
# ============================================================================
print("\n" + "="*80)
print("3. PHÂN TÍCH CÁC ĐẶC TRƯNG RIÊNG LẺ")
print("="*80)

print(f"\n🔍 Loại dữ liệu: TẤT CẢ là CATEGORICAL")
print(f"   Dataset này chỉ có categorical features (không có numerical)")

print(f"\n📊 Phân tích từng feature:")

for i, col in enumerate(df.columns, 1):
    print(f"\n{'='*80}")
    print(f"{i}. Feature: '{col}'")
    print(f"{'='*80}")
    
    # Unique values
    unique_count = df[col].nunique()
    unique_values = sorted(df[col].unique())
    
    print(f"   • Số giá trị unique:  {unique_count}")
    print(f"   • Giá trị:            {unique_values}")
    
    # Value counts
    value_counts = df[col].value_counts()
    value_pct = df[col].value_counts(normalize=True) * 100
    
    print(f"\n   📊 Phân bố tần suất:")
    for val, count in value_counts.head(10).items():
        pct = value_pct[val]
        bar_length = int(pct / 2)  # Scale to max 50 chars
        print(f"      '{val}': {count:5,} ({pct:5.2f}%) {'█' * bar_length}")
    
    if len(value_counts) > 10:
        print(f"      ... ({len(value_counts) - 10} giá trị khác)")

# ============================================================================
# 4. PHÂN TÍCH MISSING VALUES
# ============================================================================
print("\n" + "="*80)
print("4. PHÂN TÍCH DỮ LIỆU THIẾU (MISSING VALUES)")
print("="*80)

# Check for '?' as missing indicator
missing_counts = {}
for col in df.columns:
    missing_count = (df[col] == '?').sum()
    if missing_count > 0:
        missing_counts[col] = missing_count

if missing_counts:
    print(f"\n⚠️  Phát hiện missing values (ký hiệu '?'):\n")
    
    for col, count in missing_counts.items():
        pct = count / len(df) * 100
        bar_length = int(pct / 2)
        print(f"   {col:30s}: {count:5,} ({pct:5.2f}%) {'█' * bar_length}")
    
    total_missing = sum(missing_counts.values())
    total_cells = df.shape[0] * df.shape[1]
    print(f"\n   📊 Tổng missing values: {total_missing:,} / {total_cells:,} cells ({total_missing/total_cells*100:.2f}%)")
    
    print(f"\n   💡 Chiến lược xử lý:")
    print(f"      • Method: MODE IMPUTATION")
    print(f"      • Lý do: Phù hợp với categorical data")
    print(f"      • Thay '?' bằng giá trị xuất hiện nhiều nhất")
    
else:
    print(f"\n✅ Không có missing values trong dataset!")

# Check for actual NaN
actual_nan = df.isnull().sum().sum()
print(f"\n   ℹ️  Actual NaN values: {actual_nan}")

# ============================================================================
# 5. PHÂN TÍCH MỐI QUAN HỆ GIỮA CÁC ĐẶC TRƯNG
# ============================================================================
print("\n" + "="*80)
print("5. PHÂN TÍCH MỐI QUAN HỆ (CHỈ CHO CATEGORICAL DATA)")
print("="*80)

print(f"\n⚠️  Lưu ý: Dataset này TẤT CẢ là categorical features")
print(f"   • Correlation matrix thông thường KHÔNG áp dụng")
print(f"   • Cần dùng các metric khác:")
print(f"      - Chi-square test (kiểm định độc lập)")
print(f"      - Cramér's V (đo lường mối quan hệ categorical)")
print(f"      - Mutual Information (thông tin tương hỗ)")

# Encode data for correlation
print(f"\n📊 Tính correlation sau khi Label Encoding:")
from sklearn.preprocessing import LabelEncoder

df_encoded = df.copy()
encoders = {}

for col in df_encoded.columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])
    encoders[col] = le

# Correlation với target
print(f"\n📊 Correlation với Target Variable (sau encoding):")
correlations = df_encoded.drop('class', axis=1).corrwith(df_encoded['class']).abs().sort_values(ascending=False)

print(f"\n   Top 10 features có correlation cao nhất với target:")
for i, (feature, corr) in enumerate(correlations.head(10).items(), 1):
    bar_length = int(abs(corr) * 40)
    print(f"   {i:2d}. {feature:30s}: {corr:6.4f} {'█' * bar_length}")

# ============================================================================
# 6. PHÂN TÍCH THỐNG KÊ CHI TIẾT
# ============================================================================
print("\n" + "="*80)
print("6. THỐNG KÊ MÔ TẢ (DESCRIPTIVE STATISTICS)")
print("="*80)

print(f"\n📊 Thống kê số lượng unique values:")
unique_stats = df.nunique().sort_values(ascending=False)

print(f"\n   {'Feature':<30s} {'Unique Values':<15s} {'% of Total':<15s}")
print(f"   {'-'*60}")
for col, count in unique_stats.items():
    pct = count / len(df) * 100
    print(f"   {col:<30s} {count:<15d} {pct:<15.2f}%")

# Entropy (measure of randomness)
print(f"\n📊 Entropy của từng feature (đo độ ngẫu nhiên):")
print(f"   (Entropy cao = nhiều giá trị khác nhau, phân bố đồng đều)")

from scipy.stats import entropy

entropies = {}
for col in df.columns:
    value_counts = df[col].value_counts()
    probs = value_counts / len(df)
    ent = entropy(probs)
    entropies[col] = ent

sorted_entropy = sorted(entropies.items(), key=lambda x: x[1], reverse=True)

print(f"\n   {'Feature':<30s} {'Entropy':<15s}")
print(f"   {'-'*45}")
for col, ent in sorted_entropy:
    bar_length = int(ent * 10)
    print(f"   {col:<30s} {ent:<6.4f} {'█' * bar_length}")

# ============================================================================
# 7. PHÂN TÍCH MỐI QUAN HỆ VỚI TARGET (CHI-SQUARE TEST)
# ============================================================================
print("\n" + "="*80)
print("7. PHÂN TÍCH MỐI QUAN HỆ VỚI TARGET (CHI-SQUARE TEST)")
print("="*80)

from scipy.stats import chi2_contingency

print(f"\n🔬 Chi-square test cho mỗi feature với target:")
print(f"   (p-value < 0.05 = có mối quan hệ có ý nghĩa)")

chi_square_results = []

for col in df.columns:
    if col != 'class':
        contingency_table = pd.crosstab(df[col], df['class'])
        chi2, p_value, dof, expected = chi2_contingency(contingency_table)
        chi_square_results.append({
            'feature': col,
            'chi2': chi2,
            'p_value': p_value
        })

# Sort by chi-square statistic
chi_square_results = sorted(chi_square_results, key=lambda x: x['chi2'], reverse=True)

print(f"\n   {'Feature':<30s} {'Chi-Square':<15s} {'p-value':<15s} {'Significant'}")
print(f"   {'-'*75}")

for result in chi_square_results[:15]:  # Top 15
    feature = result['feature']
    chi2_val = result['chi2']
    p_val = result['p_value']
    significant = "✅ Yes" if p_val < 0.05 else "❌ No"
    
    print(f"   {feature:<30s} {chi2_val:<15.2f} {p_val:<15.4e} {significant}")

# ============================================================================
# 8. KẾT LUẬN EDA
# ============================================================================
print("\n" + "="*80)
print("8. KẾT LUẬN TỪ EDA")
print("="*80)

print(f"""
✅ CẤU TRÚC DATASET:
   • Total: {df.shape[0]:,} samples, {df.shape[1]} features
   • Tất cả features đều là categorical
   • Không có numerical features

✅ TARGET VARIABLE:
   • Balanced dataset (ratio: {ratio:.4f}:1)
   • Edible: {target_counts['e']:,} ({target_pct['e']:.2f}%)
   • Poisonous: {target_counts['p']:,} ({target_pct['p']:.2f}%)

✅ MISSING VALUES:
   • Có {len(missing_counts)} cột chứa missing values ('?')
   • Tổng: {sum(missing_counts.values()) if missing_counts else 0:,} missing cells
   • Chiến lược: Mode imputation

✅ FEATURES QUAN TRỌNG (theo Chi-square):
   Top 5 features có mối quan hệ mạnh nhất với target:
""")

for i, result in enumerate(chi_square_results[:5], 1):
    print(f"   {i}. {result['feature']:<30s} (Chi² = {result['chi2']:.2f})")

print(f"""
✅ KHUYẾN NGHỊ:
   • Dataset phù hợp cho classification
   • Cần label encoding cho all features
   • Dùng stratified split để giữ class balance
   • Feature selection dựa trên chi-square hoặc mutual information
   • Tree-based models (XGBoost, Random Forest) phù hợp nhất
""")

print("\n" + "="*80)
print("EDA COMPLETED SUCCESSFULLY!")
print("="*80)

# Save summary to file
print(f"\n💾 Saving EDA summary...")

eda_summary = {
    'total_samples': df.shape[0],
    'total_features': df.shape[1] - 1,
    'target_distribution': target_counts.to_dict(),
    'imbalance_ratio': ratio,
    'missing_columns': list(missing_counts.keys()) if missing_counts else [],
    'top_features_chi2': [r['feature'] for r in chi_square_results[:10]]
}

import json
with open('eda_summary.json', 'w') as f:
    json.dump(eda_summary, f, indent=2)

print(f"✅ EDA summary saved to: eda_summary.json")

