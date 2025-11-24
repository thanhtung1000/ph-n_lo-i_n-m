"""
Quản lý mô hình XGBoost phân loại nấm
"""
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os

MODEL_FILE = 'models/mushroom_model.pkl'
ENCODER_FILE = 'models/label_encoders.pkl'

# Ánh xạ tiếng Việt cho các tính chất nấm
FEATURE_DESCRIPTIONS = {
    'cap-shape': {
        'name': 'Hình dạng nón',
        'values': {
            'b': 'Hình quả chuông',
            'c': 'Hình nón',
            'x': 'Hình lồi',
            'f': 'Phẳng',
            'k': 'Hình thẳng',
            's': 'Hình cầu'
        }
    },
    'cap-surface': {
        'name': 'Bề mặt nón',
        'values': {
            'f': 'Sợi',
            'g': 'Rãnh',
            's': 'Nhẵn',
            'y': 'Dính'
        }
    },
    'cap-color': {
        'name': 'Màu nón',
        'values': {
            'n': 'Nâu',
            'b': 'Đỏ',
            'c': 'Quạng',
            'g': 'Xám',
            'r': 'Xanh',
            'p': 'Hồng',
            'u': 'Tím',
            'e': 'Đỏ nhạt',
            'w': 'Trắng',
            'y': 'Vàng'
        }
    },
    'bruises': {
        'name': 'Có bầm tím',
        'values': {
            't': 'Có',
            'f': 'Không'
        }
    },
    'odor': {
        'name': 'Mùi hương',
        'values': {
            'a': 'Hương hoa',
            'l': 'Hương lạ (không phải hương hoa)',
            'c': 'Có mùi hóa chất',
            'y': 'Mùi hành cây',
            'f': 'Mùi khó chịu',
            'm': 'Mùi gây buồn nôn',
            'n': 'Không mùi',
            'p': 'Mùi như hạt tiêu',
            's': 'Mùi cay khó chịu'
        }
    },
    'gill-attachment': {
        'name': 'Cách gắn mang',
        'values': {
            'a': 'Gắn',
            'd': 'Rời',
            'e': 'Miễn phí',
            'f': 'Gắn tự do'
        }
    },
    'gill-spacing': {
        'name': 'Khoảng cách mang',
        'values': {
            'c': 'Chặt',
            'w': 'Rộng'
        }
    },
    'gill-size': {
        'name': 'Kích thước mang',
        'values': {
            'b': 'Rộng',
            'n': 'Hẹp'
        }
    },
    'gill-color': {
        'name': 'Màu mang',
        'values': {
            'n': 'Nâu',
            'b': 'Đỏ',
            'c': 'Quạng',
            'g': 'Xám',
            'h': 'Hơi xám',
            'k': 'Đen',
            'o': 'Cam',
            'p': 'Hồng',
            'r': 'Xanh',
            'u': 'Tím',
            'e': 'Đỏ nhạt',
            'w': 'Trắng',
            'y': 'Vàng'
        }
    },
    'stalk-shape': {
        'name': 'Hình dạng thân',
        'values': {
            'e': 'Mở rộng',
            't': 'Sắp tới'
        }
    },
    'stalk-root': {
        'name': 'Loại gốc thân',
        'values': {
            'b': 'Bầu cua',
            'c': 'Clup',
            'u': 'Cúp',
            'e': 'Bằng',
            'z': 'Gốc',
            'r': 'Rễ',
            '?': 'Không rõ'
        }
    },
    'stalk-surface-above-ring': {
        'name': 'Bề mặt thân trên vành',
        'values': {
            'f': 'Sợi',
            'y': 'Dính',
            'k': 'Lông',
            's': 'Nhẵn'
        }
    },
    'stalk-surface-below-ring': {
        'name': 'Bề mặt thân dưới vành',
        'values': {
            'f': 'Sợi',
            'y': 'Dính',
            'k': 'Lông',
            's': 'Nhẵn'
        }
    },
    'stalk-color-above-ring': {
        'name': 'Màu thân trên vành',
        'values': {
            'n': 'Nâu',
            'b': 'Đỏ',
            'c': 'Quạng',
            'e': 'Đỏ nhạt',
            'g': 'Xám',
            'o': 'Cam',
            'p': 'Hồng',
            'w': 'Trắng',
            'y': 'Vàng'
        }
    },
    'stalk-color-below-ring': {
        'name': 'Màu thân dưới vành',
        'values': {
            'n': 'Nâu',
            'b': 'Đỏ',
            'c': 'Quạng',
            'e': 'Đỏ nhạt',
            'g': 'Xám',
            'o': 'Cam',
            'p': 'Hồng',
            'w': 'Trắng',
            'y': 'Vàng'
        }
    },
    'veil-type': {
        'name': 'Loại màn che',
        'values': {
            'p': 'Một phần',
            'u': 'Toàn bộ'
        }
    },
    'veil-color': {
        'name': 'Màu màn che',
        'values': {
            'n': 'Nâu',
            'o': 'Cam',
            'w': 'Trắng',
            'y': 'Vàng'
        }
    },
    'ring-number': {
        'name': 'Số lượng vành',
        'values': {
            'n': 'Không',
            'o': 'Một',
            't': 'Hai'
        }
    },
    'ring-type': {
        'name': 'Loại vành',
        'values': {
            'c': 'Hình giỏ',
            'e': 'Có thể xoá bỏ',
            'f': 'Lơ lửng',
            'l': 'Lông',
            'n': 'Không',
            'p': 'Treo',
            's': 'Đơn giản',
            'z': 'Đốc'
        }
    },
    'spore-print-color': {
        'name': 'Màu dấu bột',
        'values': {
            'k': 'Đen',
            'n': 'Nâu',
            'b': 'Nâu đỏ',
            'h': 'Hơi xám',
            'r': 'Xanh',
            'o': 'Cam',
            'u': 'Tím',
            'w': 'Trắng',
            'y': 'Vàng'
        }
    },
    'population': {
        'name': 'Quy mô quần xã',
        'values': {
            'a': 'Phong phú',
            'c': 'Tập trung',
            'n': 'Số lượng',
            's': 'Ít',
            'v': 'Rất ít'
        }
    },
    'habitat': {
        'name': 'Môi trường sống',
        'values': {
            'g': 'Cáo trông',
            'l': 'Lá',
            'm': 'Cỏ',
            'p': 'Đường',
            'u': 'Dưới rễ',
            'w': 'Rác',
            'd': 'Gỗ'
        }
    }
}

def load_model():
    """Tải mô hình đã huấn luyện"""
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"Không tìm thấy mô hình tại {MODEL_FILE}. Vui lòng chạy app.py trước.")
    
    model = joblib.load(MODEL_FILE)
    encoders = joblib.load(ENCODER_FILE)
    
    return model, encoders

def get_feature_info():
    """Lấy thông tin về các tính chất"""
    return FEATURE_DESCRIPTIONS

# Giá trị mặc định cho các trường không được nhập (mode values từ training set)
DEFAULT_FEATURE_VALUES = {
    'cap-shape': 'x',
    'cap-surface': 'y',
    'cap-color': 'n',
    'bruises': 'f',
    'odor': 'n',
    'gill-attachment': 'f',
    'gill-spacing': 'c',
    'gill-size': 'b',
    'gill-color': 'b',
    'stalk-shape': 't',
    'stalk-root': 'b',
    'stalk-surface-above-ring': 's',
    'stalk-surface-below-ring': 's',
    'stalk-color-above-ring': 'w',
    'stalk-color-below-ring': 'w',
    'veil-type': 'p',
    'veil-color': 'w',
    'ring-number': 'o',
    'ring-type': 'p',
    'spore-print-color': 'w',
    'population': 'v',
    'habitat': 'd'
}

def predict_mushroom(features_dict, model, encoders):
    """
    Dự đoán loại nấm
    
    Args:
        features_dict: Dictionary với key là tên tính chất và value là giá trị
        model: Mô hình XGBoost
        encoders: Dictionary chứa các LabelEncoder
    
    Returns:
        prediction: 'edible' hoặc 'poisonous'
        confidence: Độ tin cậy
    """
    # Điền các giá trị mặc định cho các trường còn thiếu (chế độ đơn giản)
    complete_features = {**DEFAULT_FEATURE_VALUES, **features_dict}
    
    # Tạo DataFrame từ features
    df = pd.DataFrame([complete_features])
    
    # Encode các giá trị
    df_encoded = df.copy()
    for col in df_encoded.columns:
        if col in encoders:
            df_encoded[col] = encoders[col].transform(df_encoded[col].astype(str))
    
    # Dự đoán
    prediction = model.predict(df_encoded)[0]
    probabilities = model.predict_proba(df_encoded)[0]
    
    # Lấy confidence cao nhất (convert float32 -> float)
    confidence = float(max(probabilities) * 100)
    
    # Ánh xạ kết quả (chỉ trả về class, không trả về text dài)
    result_class = 'edible' if prediction == 0 else 'poisonous'
    
    return result_class, confidence
