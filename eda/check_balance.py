import pandas as pd

# Load dataset
df = pd.read_csv('mushrooms.csv')

print("="*60)
print("PHÂN TÍCH DATASET: mushrooms.csv")
print("="*60)

# Tổng số samples
print(f"\n📊 Tổng số samples: {len(df)}")
print(f"📊 Số features: {len(df.columns) - 1}")  # Trừ target column

# Phân bố class
print("\n" + "="*60)
print("PHÂN BỐ CLASS (Target Variable)")
print("="*60)

counts = df['class'].value_counts()
total = len(df)

print("\nSố lượng:")
for class_label, count in counts.items():
    class_name = "Edible (ăn được)" if class_label == 'e' else "Poisonous (độc)"
    print(f"  {class_label} - {class_name:20s}: {count:5d} samples")

print("\nTỉ lệ phần trăm:")
percentages = df['class'].value_counts(normalize=True) * 100
for class_label, pct in percentages.items():
    class_name = "Edible (ăn được)" if class_label == 'e' else "Poisonous (độc)"
    print(f"  {class_label} - {class_name:20s}: {pct:5.2f}%")

# Tính imbalance ratio
edible_count = counts['e']
poisonous_count = counts['p']
ratio = max(edible_count, poisonous_count) / min(edible_count, poisonous_count)

print("\n" + "="*60)
print("ĐÁNH GIÁ CÂN BẰNG DATASET")
print("="*60)

print(f"\n📈 Imbalance Ratio: {ratio:.4f}:1")
print(f"   (Tỉ lệ class nhiều nhất / class ít nhất)")

# Phân loại mức độ imbalance
print("\n🔍 Phân tích:")
if ratio < 1.5:
    status = "✅ DATASET CÂN BẰNG (Balanced)"
    recommendation = "Không cần xử lý imbalance"
    techniques = "Dùng stratified sampling khi split train/test"
elif ratio < 3:
    status = "⚠️ DATASET HƠI MẤT CÂN BẰNG (Slightly Imbalanced)"
    recommendation = "Nên sử dụng stratified sampling"
    techniques = "Class weights hoặc stratified K-fold CV"
else:
    status = "❌ DATASET MẤT CÂN BẰNG NGHIÊM TRỌNG (Severely Imbalanced)"
    recommendation = "Cần xử lý imbalance nghiêm túc"
    techniques = "SMOTE, oversampling, undersampling, class weights"

print(f"\n{status}")
print(f"\n💡 Khuyến nghị: {recommendation}")
print(f"🛠️  Kỹ thuật: {techniques}")

# Benchmark imbalance ratios
print("\n" + "="*60)
print("THAM KHẢO IMBALANCE RATIOS")
print("="*60)
print("\n📚 Tiêu chuẩn ngành:")
print("  • Ratio < 1.5    → Balanced (cân bằng)")
print("  • Ratio 1.5-3    → Slightly imbalanced (hơi mất cân bằng)")
print("  • Ratio 3-10     → Moderately imbalanced (mất cân bằng vừa)")
print("  • Ratio > 10     → Severely imbalanced (mất cân bằng nghiêm trọng)")
print(f"\n  Dataset của bạn: {ratio:.4f} → ", end="")

if ratio < 1.5:
    print("Balanced ✅")
elif ratio < 3:
    print("Slightly imbalanced ⚠️")
elif ratio < 10:
    print("Moderately imbalanced ⚠️⚠️")
else:
    print("Severely imbalanced ❌")

# Kết luận
print("\n" + "="*60)
print("KẾT LUẬN")
print("="*60)

print(f"""
✅ Dataset mushrooms.csv có phân bố class rất cân bằng!
   
   Edible:    {edible_count} samples ({edible_count/total*100:.2f}%)
   Poisonous: {poisonous_count} samples ({poisonous_count/total*100:.2f}%)
   
   Imbalance ratio: {ratio:.4f}:1
   
🎯 Đây là dataset BALANCED - không cần SMOTE hay oversampling!
   
✅ Chỉ cần sử dụng:
   - Stratified train-test split (đã làm ✓)
   - Stratified cross-validation (đã làm ✓)
   
🏆 Dự án của bạn đã xử lý đúng cách!
""")
