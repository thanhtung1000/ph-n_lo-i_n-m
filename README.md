# 🍄 Mushroom Classification with Deep Learning

[![Python](https://img.shields.io/badge/Python-3.9-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-100%25%20Accuracy-brightgreen.svg)]()
[![Autoencoder](https://img.shields.io/badge/Autoencoder-99.94%25%20Accuracy-green.svg)]()
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> 🔬 **Phân loại nấm ăn được/độc hại** sử dụng 2 phương pháp: **Traditional Feature Engineering** và **Deep Learning Autoencoder**

---

## 📖 Giới thiệu

Dự án so sánh **hai luồng xử lý đặc trưng** để phân loại nấm từ UCI Mushroom Dataset (8,124 mẫu, 22 đặc trưng):

- **Luồng A (Traditional)**: Label Encoding + XGBoost → **100% accuracy**
- **Luồng B (Deep Learning)**: Autoencoder (22→10 features) + XGBoost → **99.94% accuracy**

### 🎯 Mục tiêu
- So sánh hiệu quả giữa **feature engineering truyền thống** và **deep learning**
- Phân tích **trade-off** giữa **số chiều đặc trưng** và **độ chính xác**
- Xây dựng **web application** thực tế cho dự đoán

---

## 📊 Dataset

**UCI Mushroom Dataset**
- **Nguồn**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/mushroom)
- **Kích thước**: 8,124 mẫu
- **Đặc trưng**: 22 categorical features
- **Target**: Edible (ăn được) / Poisonous (độc)
- **Balance**: 51.8% Edible, 48.2% Poisonous ✅ Balanced
- **Missing values**: 2,480 (30.5%) trong cột `stalk-root`

---

## 🏗️ Kiến trúc Dự án

```
hocmaysave/
│
├── 📊 data/                          # Dataset
│   └── mushrooms.csv                 # 8,124 samples, 22 features
│
├── 📈 eda/                           # Exploratory Data Analysis
│   ├── eda_analysis.py               # Phân tích EDA đầy đủ
│   ├── plots/                        # 7 biểu đồ EDA
│   └── eda_summary.json              # Kết quả JSON
│
├── 🔵 traditional_features/          # LUỒNG A (100% accuracy)
│   ├── train_traditional.py          # Train với 22 features
│   └── traditional_summary.json      # Kết quả
│
├── 🟢 autoencoder_features/          # LUỒNG B (99.94% accuracy)
│   ├── train_autoencoder.py          # Autoencoder 22→10
│   ├── visualize_autoencoder.py      # Tạo biểu đồ
│   ├── plots/                        # 3 biểu đồ Autoencoder
│   ├── encoded_features.csv          # 10 features nén
│   └── autoencoder_summary.json      # Kết quả
│
├── 🔄 compare_two_approaches.py      # So sánh 2 luồng
├── 📊 comparison_results.csv         # Kết quả chi tiết
│
├── 🌐 app_web.py                     # Flask Web Application
├── 📚 docs/                          # Documentation đầy đủ
└── 📋 requirements.txt               # Dependencies
├── 🔧 requirements.txt               # Dependencies
└── 📦 models/                        # Thư mục lưu models khác
```

## 🚀 Quick Start

### 1️⃣ Cài đặt dependencies
```bash
pip install -r requirements.txt
```

### 2️⃣ Chạy EDA
```bash
cd eda
python eda_analysis.py
```

### 3️⃣ Train Luồng A (Traditional Features)
```bash
cd traditional_features
python app.py
```

### 4️⃣ Train Luồng B (Autoencoder)
```bash
cd autoencoder_features
python train_autoencoder.py
```

### 5️⃣ So sánh hai luồng
```bash
python compare_two_approaches.py
```

### 6️⃣ Chạy web application
```bash
python app_web.py
# Mở browser: http://localhost:5000
```

## 📊 Kết quả

### Luồng A: Traditional Features
- **Features:** 22 (Label Encoding)
- **XGBoost Accuracy:** 100%
- **F1-Score:** 100%
- **Ưu điểm:** Đơn giản, accuracy cao, tính diễn giải tốt

### Luồng B: Autoencoder Features
- **Features:** 10 (compressed from 22)
- **XGBoost Accuracy:** ~95-98%
- **Compression:** 54.5% reduction
- **Ưu điểm:** Ít features hơn, tự động học

### Kết luận
**Luồng A tốt hơn** cho bài toán này vì:
- Dữ liệu categorical đơn giản
- Features gốc đã có ý nghĩa rõ ràng
- Không cần compression (22 features không nhiều)
- Tính diễn giải quan trọng trong classification y học

## 📝 Documentation

- `docs/REPORT.md` - Báo cáo chính thức đầy đủ
- `docs/BAO_CAO_TONG_HOP.md` - Tổng hợp kỹ thuật chi tiết
- `docs/CHECKLIST_EDA.md` - Validation yêu cầu EDA

## 🧪 Testing

```bash
cd utils
python test_web_api.py
```
<img width="1842" height="743" alt="image" src="https://github.com/user-attachments/assets/691c4178-8270-4fb1-9f41-fbdb98d1a116" />
<img width="1835" height="847" alt="image" src="https://github.com/user-attachments/assets/33c413da-4d5a-420a-8742-92011d124667" />


