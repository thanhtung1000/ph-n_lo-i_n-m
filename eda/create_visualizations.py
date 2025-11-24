"""
TẠO CÁC BIỂU ĐỒ TRỰC QUAN CHO EDA
Đáp ứng yêu cầu "trực quan hóa" trong đề tài
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.preprocessing import LabelEncoder
import os
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

print("="*80)
print("TẠO CÁC BIỂU ĐỒ TRỰC QUAN CHO EDA")
print("="*80)

# Create output folder
output_dir = os.path.join(os.path.dirname(__file__), 'plots')
os.makedirs(output_dir, exist_ok=True)
print(f"\n📁 Output folder: {output_dir}")

# Load data
csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'mushrooms.csv')
df = pd.read_csv(csv_path)

print(f"✓ Loaded data: {df.shape[0]:,} samples, {df.shape[1]} features")

# ============================================================================
# 1. BIỂU ĐỒ PHÂN BỐ TARGET VARIABLE
# ============================================================================
print(f"\n1. Creating target distribution plot...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar chart
target_counts = df['class'].value_counts()
colors = ['#2ecc71', '#e74c3c']  # Green for edible, red for poisonous
target_counts.plot(kind='bar', ax=axes[0], color=colors, edgecolor='black', alpha=0.7)
axes[0].set_title('Phân Bố Target Variable (Class)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Class', fontsize=12)
axes[0].set_ylabel('Số lượng mẫu', fontsize=12)
axes[0].set_xticklabels(['Edible (Ăn được)', 'Poisonous (Độc)'], rotation=0)
axes[0].grid(axis='y', alpha=0.3)

# Add value labels on bars
for i, (idx, val) in enumerate(target_counts.items()):
    pct = val / df.shape[0] * 100
    axes[0].text(i, val + 100, f'{val:,}\n({pct:.1f}%)', 
                ha='center', va='bottom', fontsize=11, fontweight='bold')

# Pie chart
target_counts.plot(kind='pie', ax=axes[1], autopct='%1.1f%%', 
                  colors=colors, startangle=90, labels=['Edible', 'Poisonous'])
axes[1].set_title('Tỷ Lệ Phân Bố Class', fontsize=14, fontweight='bold')
axes[1].set_ylabel('')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '1_target_distribution.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Saved: 1_target_distribution.png")

# ============================================================================
# 2. BIỂU ĐỒ TOP 10 FEATURES (CHI-SQUARE)
# ============================================================================
print(f"\n2. Creating top features plot (Chi-square)...")

# Calculate chi-square
chi_square_results = []
for col in df.columns:
    if col != 'class':
        contingency_table = pd.crosstab(df[col], df['class'])
        chi2, p_value, dof, expected = chi2_contingency(contingency_table)
        chi_square_results.append({'feature': col, 'chi2': chi2, 'p_value': p_value})

chi_df = pd.DataFrame(chi_square_results).sort_values('chi2', ascending=False).head(10)

plt.figure(figsize=(12, 6))
bars = plt.barh(range(len(chi_df)), chi_df['chi2'], color='steelblue', edgecolor='black', alpha=0.7)
plt.yticks(range(len(chi_df)), chi_df['feature'])
plt.xlabel('Chi-Square Statistic', fontsize=12, fontweight='bold')
plt.ylabel('Feature', fontsize=12, fontweight='bold')
plt.title('Top 10 Features Quan Trọng Nhất (Chi-Square Test)', fontsize=14, fontweight='bold')
plt.grid(axis='x', alpha=0.3)

# Add value labels
for i, (idx, row) in enumerate(chi_df.iterrows()):
    plt.text(row['chi2'] + 100, i, f"{row['chi2']:.0f}", 
            va='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '2_top_features_chi2.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Saved: 2_top_features_chi2.png")

# ============================================================================
# 3. BIỂU ĐỒ VALUE COUNTS CHO TOP 6 FEATURES
# ============================================================================
print(f"\n3. Creating value distribution plots for top features...")

top_features = chi_df['feature'].head(6).tolist()

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for idx, feature in enumerate(top_features):
    value_counts = df[feature].value_counts().head(10)
    
    axes[idx].bar(range(len(value_counts)), value_counts.values, 
                 color='coral', edgecolor='black', alpha=0.7)
    axes[idx].set_xticks(range(len(value_counts)))
    axes[idx].set_xticklabels(value_counts.index, rotation=45, ha='right')
    axes[idx].set_title(f'{feature}', fontsize=12, fontweight='bold')
    axes[idx].set_ylabel('Số lượng', fontsize=10)
    axes[idx].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, val in enumerate(value_counts.values):
        axes[idx].text(i, val + max(value_counts.values)*0.01, f'{val:,}', 
                      ha='center', va='bottom', fontsize=9)

plt.suptitle('Phân Bố Giá Trị Của Top 6 Features Quan Trọng', 
            fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '3_top6_features_distribution.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Saved: 3_top6_features_distribution.png")

# ============================================================================
# 4. BIỂU ĐỒ MISSING VALUES
# ============================================================================
print(f"\n4. Creating missing values plot...")

missing_counts = {}
for col in df.columns:
    missing_count = (df[col] == '?').sum()
    if missing_count > 0:
        missing_counts[col] = missing_count

if missing_counts:
    plt.figure(figsize=(10, 5))
    
    cols = list(missing_counts.keys())
    counts = list(missing_counts.values())
    percentages = [c / len(df) * 100 for c in counts]
    
    bars = plt.bar(range(len(cols)), percentages, color='#e74c3c', edgecolor='black', alpha=0.7)
    plt.xticks(range(len(cols)), cols, rotation=45, ha='right')
    plt.ylabel('Phần trăm Missing (%)', fontsize=12, fontweight='bold')
    plt.title('Missing Values trong Dataset (ký hiệu "?")', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, (count, pct) in enumerate(zip(counts, percentages)):
        plt.text(i, pct + 0.5, f'{count:,}\n({pct:.1f}%)', 
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '4_missing_values.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: 4_missing_values.png")
else:
    print(f"   ⚠️  No missing values found - skipping plot")

# ============================================================================
# 5. CORRELATION MATRIX (SAU KHI ENCODE)
# ============================================================================
print(f"\n5. Creating correlation matrix...")

# Encode data
df_encoded = df.copy()
for col in df_encoded.columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])

# Calculate correlation
corr_matrix = df_encoded.corr()

# Plot heatmap
plt.figure(figsize=(16, 14))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # Mask upper triangle

sns.heatmap(corr_matrix, mask=mask, annot=False, cmap='coolwarm', center=0,
           square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})

plt.title('Ma Trận Tương Quan (Correlation Matrix)\n(Sau khi Label Encoding)', 
         fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '5_correlation_matrix.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Saved: 5_correlation_matrix.png")

# ============================================================================
# 6. CORRELATION VỚI TARGET
# ============================================================================
print(f"\n6. Creating correlation with target plot...")

target_corr = df_encoded.drop('class', axis=1).corrwith(df_encoded['class']).abs().sort_values(ascending=False).head(15)

plt.figure(figsize=(12, 7))
bars = plt.barh(range(len(target_corr)), target_corr.values, color='teal', edgecolor='black', alpha=0.7)
plt.yticks(range(len(target_corr)), target_corr.index)
plt.xlabel('Correlation (absolute value)', fontsize=12, fontweight='bold')
plt.ylabel('Feature', fontsize=12, fontweight='bold')
plt.title('Top 15 Features Có Correlation Cao Nhất Với Target', fontsize=14, fontweight='bold')
plt.grid(axis='x', alpha=0.3)

# Add value labels
for i, val in enumerate(target_corr.values):
    plt.text(val + 0.01, i, f'{val:.3f}', va='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '6_correlation_with_target.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Saved: 6_correlation_with_target.png")

# ============================================================================
# 7. ENTROPY DISTRIBUTION
# ============================================================================
print(f"\n7. Creating entropy distribution plot...")

from scipy.stats import entropy

entropies = {}
for col in df.columns:
    value_counts = df[col].value_counts()
    probs = value_counts / len(df)
    ent = entropy(probs)
    entropies[col] = ent

entropy_df = pd.DataFrame(list(entropies.items()), columns=['feature', 'entropy']).sort_values('entropy', ascending=False).head(15)

plt.figure(figsize=(12, 7))
bars = plt.barh(range(len(entropy_df)), entropy_df['entropy'], color='orange', edgecolor='black', alpha=0.7)
plt.yticks(range(len(entropy_df)), entropy_df['feature'])
plt.xlabel('Entropy (độ ngẫu nhiên)', fontsize=12, fontweight='bold')
plt.ylabel('Feature', fontsize=12, fontweight='bold')
plt.title('Top 15 Features Có Entropy Cao Nhất\n(Entropy cao = Phân bố đồng đều, nhiều giá trị khác nhau)', 
         fontsize=14, fontweight='bold')
plt.grid(axis='x', alpha=0.3)

# Add value labels
for i, (idx, row) in enumerate(entropy_df.iterrows()):
    plt.text(row['entropy'] + 0.05, i, f"{row['entropy']:.2f}", 
            va='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '7_entropy_distribution.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✓ Saved: 7_entropy_distribution.png")

# ============================================================================
# SUMMARY
# ============================================================================
print(f"\n{'='*80}")
print(f"✅ TẤT CẢ BIỂU ĐỒ ĐÃ ĐƯỢC TẠO THÀNH CÔNG!")
print(f"{'='*80}")

print(f"\n📊 Danh sách biểu đồ đã tạo:")
print(f"   1. 1_target_distribution.png       - Phân bố target variable")
print(f"   2. 2_top_features_chi2.png         - Top features quan trọng")
print(f"   3. 3_top6_features_distribution.png - Phân bố 6 features hàng đầu")
print(f"   4. 4_missing_values.png            - Missing values")
print(f"   5. 5_correlation_matrix.png        - Ma trận correlation")
print(f"   6. 6_correlation_with_target.png   - Correlation với target")
print(f"   7. 7_entropy_distribution.png      - Entropy của features")

print(f"\n📁 Vị trí: {output_dir}")

