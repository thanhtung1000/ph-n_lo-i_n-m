"""
Ứng dụng Web Flask - Hệ Thống Phân Loại Nấm
Sử dụng mô hình XGBoost đã huấn luyện từ app.py
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import sys

# Add utils folder to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'utils'))
from model_utils import load_model, get_feature_info, predict_mushroom

# Khởi tạo ứng dụng Flask
app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False  # Hỗ trợ Unicode (tiếng Việt)

# Tải mô hình khi ứng dụng khởi động
try:
    model, encoders = load_model()
    print("✓ Mô hình được tải thành công!")
except FileNotFoundError as e:
    print(f"✗ Lỗi: {e}")
    sys.exit(1)

@app.route('/favicon.ico')
def favicon():
    """Trả về favicon (tránh 404)"""
    return '', 204  # No content

@app.route('/')
def index():
    """Hiển thị trang chính"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint để phân loại nấm
    
    Request JSON:
        {
            "cap-shape": "x",
            "cap-surface": "s",
            ...
        }
    
    Response JSON:
        {
            "result": "ĂN ĐƯỢC (An toàn)" hoặc "ĐỘC (Không ăn)",
            "class": "edible" hoặc "poisonous",
            "confidence": 95.5
        }
    """
    try:
        # Lấy dữ liệu từ request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'Không có dữ liệu được gửi'}), 400
        
        # Kiểm tra 7 trường bắt buộc
        required_fields = [
            'gill-color', 'ring-type', 'population', 'gill-spacing', 
            'gill-size', 'odor', 'stalk-root'
        ]
        
        missing_fields = [field for field in required_fields if field not in data or not data[field]]
        if missing_fields:
            return jsonify({
                'error': f'Các trường bắt buộc bị thiếu: {", ".join(missing_fields)}'
            }), 400
        
        # Dự đoán
        result_class, confidence = predict_mushroom(data, model, encoders)
        
        # Tạo message tiếng Việt dựa trên class
        if result_class == 'edible':
            result_message = 'Nấm ăn được (An toàn)'
        else:
            result_message = 'Nấm độc (NGUY HIỂM - Không ăn!)'
        
        # Trả về kết quả
        return jsonify({
            'result': result_message,
            'class': result_class,
            'confidence': confidence
        })
    
    except ValueError as e:
        return jsonify({'error': f'Lỗi giá trị: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Lỗi máy chủ: {str(e)}'}), 500

@app.route('/api/features')
def get_features():
    """API endpoint để lấy thông tin về các tính chất"""
    return jsonify(get_feature_info())

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'message': 'Hệ thống phân loại nấm hoạt động bình thường'
    })

@app.errorhandler(404)
def not_found(error):
    """Xử lý lỗi 404"""
    return jsonify({'error': 'Không tìm thấy trang'}), 404

@app.errorhandler(500)
def server_error(error):
    """Xử lý lỗi 500"""
    return jsonify({'error': 'Lỗi máy chủ nội bộ'}), 500

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🍄 HỆ THỐNG PHÂN LOẠI NẤM")
    print("="*60)
    print("\n✓ Mô hình XGBoost đã được tải")
    print("✓ Ứng dụng Flask sẵn sàng")
    print("\n🌐 Mở trình duyệt và truy cập: http://localhost:5000")
    print("   hoặc: http://127.0.0.1:5000")
    print("\n⚠️  Nhấn Ctrl+C để dừng máy chủ")
    print("="*60 + "\n")
    
    # Chạy ứng dụng
    # debug=True: tự động reload khi có thay đổi code
    # host='0.0.0.0': cho phép truy cập từ máy khác (nếu cần)
    app.run(debug=True, host='127.0.0.1', port=5000)
