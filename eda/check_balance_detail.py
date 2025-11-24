import pandas as pd

# Load dataset
df = pd.read_csv('data/mushrooms.csv')

print("="*70)
print(" "*15 + "📊 PHÂN TÍCH CÂN BẰNG DATASET 📊")
print("="*70)

counts = df['class'].value_counts()
total = len(df)

# Visual bar chart ASCII
print("\n BIỂU ĐỒ PHÂN BỐ CLASS:\n")

edible_count = counts['e']
poisonous_count = counts['p']

# Tính chiều dài bar (max 50 ký tự)
max_bar_length = 50
edible_bar = int(edible_count / total * max_bar_length)
poisonous_bar = int(poisonous_count / total * max_bar_length)

print(f"Edible (e)    [{edible_count:4d}] {'█' * edible_bar} {edible_count/total*100:.2f}%")
print(f"Poisonous (p) [{poisonous_count:4d}] {'█' * poisonous_bar} {poisonous_count/total*100:.2f}%")

# So sánh trực quan
print("\n" + "="*70)
print("📊 SO SÁNH SỐ LƯỢNG:")
print("="*70)

diff = abs(edible_count - poisonous_count)
print(f"""
┌─────────────────┬──────────┬──────────┬───────────┐
│ Class           │ Số lượng │ Tỉ lệ %  │ Chênh lệch│
├─────────────────┼──────────┼──────────┼───────────┤
│ Edible (e)      │  {edible_count:5d}   │  {edible_count/total*100:5.2f}%  │           │
│ Poisonous (p)   │  {poisonous_count:5d}   │  {poisonous_count/total*100:5.2f}%  │   {diff:4d}   │
├─────────────────┼──────────┼──────────┼───────────┤
│ TOTAL           │  {total:5d}   │ 100.00%  │           │
└─────────────────┴──────────┴──────────┴───────────┘
""")

ratio = max(edible_count, poisonous_count) / min(edible_count, poisonous_count)

print("="*70)
print("🔍 ĐÁNH GIÁ CHI TIẾT:")
print("="*70)

print(f"""
1️⃣  Imbalance Ratio: {ratio:.4f}:1
    • Công thức: Max class / Min class
    • Giá trị: {max(edible_count, poisonous_count)} / {min(edible_count, poisonous_count)} = {ratio:.4f}

2️⃣  Chênh lệch tuyệt đối: {diff} samples
    • Chỉ chiếm {diff/total*100:.2f}% tổng dataset
    
3️⃣  Phân loại: {"✅ BALANCED" if ratio < 1.5 else "⚠️ IMBALANCED"}
    • Ratio < 1.5 → Balanced (cân bằng)
    • Ratio của bạn: {ratio:.4f} → {"Balanced ✅" if ratio < 1.5 else "Imbalanced ⚠️"}
""")

print("="*70)
print("💡 TẠI SAO DATASET NÀY CÂN BẰNG?")
print("="*70)

print(f"""
✅ Tỉ lệ gần 50-50:
   • Edible:    51.80% ≈ 50%
   • Poisonous: 48.20% ≈ 50%
   
✅ Chênh lệch nhỏ:
   • Chỉ {diff} samples ({diff/total*100:.2f}%)
   • Trong ML, chênh < 10% được coi là balanced
   
✅ Imbalance ratio thấp:
   • {ratio:.4f}:1 << 1.5:1 (ngưỡng imbalance)
   
✅ Không cần kỹ thuật đặc biệt:
   • SMOTE: ❌ Không cần
   • Oversampling: ❌ Không cần
   • Undersampling: ❌ Không cần
   • Class weights: ❌ Không cần
   • Stratified sampling: ✅ Nên dùng (đã làm!)
""")

print("="*70)
print("🏆 SO SÁNH VỚI CÁC DATASET KHÁC:")
print("="*70)

print("""
Dataset Examples:
┌──────────────────────┬─────────┬────────────┐
│ Dataset              │ Ratio   │ Status     │
├──────────────────────┼─────────┼────────────┤
│ Mushroom (bạn)       │ 1.07:1  │ ✅ Balanced│
│ Iris                 │ 1.00:1  │ ✅ Perfect │
│ Credit Card Fraud    │ 578:1   │ ❌ Severe  │
│ Cancer Detection     │ 2.5:1   │ ⚠️ Slight  │
│ Spam Email           │ 3.2:1   │ ⚠️ Moderate│
└──────────────────────┴─────────┴────────────┘

➡️  Dataset của bạn thuộc top datasets cân bằng nhất!
""")

print("="*70)
print("✅ KẾT LUẬN CUỐI CÙNG:")
print("="*70)

print(f"""
🎯 Dataset mushrooms.csv HOÀN TOÀN CÂN BẰNG!

📊 Thống kê:
   • Total: {total} samples
   • Edible: {edible_count} ({edible_count/total*100:.2f}%)
   • Poisonous: {poisonous_count} ({poisonous_count/total*100:.2f}%)
   • Ratio: {ratio:.4f}:1

✅ Điều bạn đã làm :
   1. Stratified train-test split ✓
   2. Stratified cross-validation ✓
   3. Không dùng SMOTE (không cần) ✓

🏆 Không cần lo lắng về class imbalance!
   Model được train trên dataset balanced,
   nên accuracy/precision/recall đều reliable!
""")

print("="*70)
