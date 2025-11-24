"""
Test độ chính xác của Web API
"""
import requests
import json

print("="*80)
print("🧪 KIỂM TRA ĐỘ CHÍNH XÁC WEB API")
print("="*80)

# Test cases từ dataset thực tế
test_cases = [
    {
        "name": "Test 1: Nấm ăn được (edible)",
        "data": {
            'gill-color': 'w',      # white
            'ring-type': 'p',       # pendant
            'population': 'v',      # several
            'gill-spacing': 'c',    # close
            'gill-size': 'b',       # broad
            'odor': 'n',           # none (không mùi)
            'stalk-root': 'b'      # bulbous
        },
        "expected": "edible"
    },
    {
        "name": "Test 2: Nấm độc (poisonous) - có mùi hôi",
        "data": {
            'gill-color': 'b',      # buff
            'ring-type': 'p',       # pendant
            'population': 'v',      # several
            'gill-spacing': 'c',    # close
            'gill-size': 'b',       # broad
            'odor': 'f',           # foul (mùi hôi) - DẤU HIỆU ĐỘC!
            'stalk-root': 'b'      # bulbous
        },
        "expected": "poisonous"
    },
    {
        "name": "Test 3: Nấm ăn được - mùi hạnh nhân",
        "data": {
            'gill-color': 'w',      # white
            'ring-type': 'p',       # pendant
            'population': 'n',      # numerous
            'gill-spacing': 'c',    # close
            'gill-size': 'n',       # narrow
            'odor': 'a',           # almond (hạnh nhân) - AN TOÀN
            'stalk-root': 'e'      # equal
        },
        "expected": "edible"
    },
    {
        "name": "Test 4: Nấm độc - mùi cay",
        "data": {
            'gill-color': 'n',      # brown
            'ring-type': 'e',       # evanescent
            'population': 's',      # scattered
            'gill-spacing': 'w',    # crowded
            'gill-size': 'b',       # broad
            'odor': 's',           # spicy (cay) - DẤU HIỆU ĐỘC!
            'stalk-root': 'c'      # club
        },
        "expected": "poisonous"
    },
    {
        "name": "Test 5: Nấm ăn được - không mùi, màu trắng",
        "data": {
            'gill-color': 'w',      # white
            'ring-type': 'p',       # pendant
            'population': 'v',      # several
            'gill-spacing': 'c',    # close
            'gill-size': 'b',       # broad
            'odor': 'n',           # none
            'stalk-root': 'b'      # bulbous
        },
        "expected": "edible"
    }
]

print("\n🔍 Đang test API endpoint: http://localhost:5000/predict\n")

correct = 0
total = len(test_cases)

for i, test in enumerate(test_cases, 1):
    print(f"\n{i}. {test['name']}")
    print("-" * 60)
    
    try:
        response = requests.post(
            'http://localhost:5000/predict',
            json=test['data'],
            timeout=5
        )
        
        if response.status_code == 200:
            result = response.json()
            
            predicted_class = result['class']
            confidence = result['confidence']
            message = result['result']
            
            is_correct = predicted_class == test['expected']
            if is_correct:
                correct += 1
                status = "✅ ĐÚNG"
            else:
                status = "❌ SAI"
            
            print(f"   Dự đoán: {predicted_class}")
            print(f"   Kỳ vọng: {test['expected']}")
            print(f"   Độ tin cậy: {confidence:.2f}%")
            print(f"   Message: {message}")
            print(f"   Kết quả: {status}")
            
        else:
            print(f"   ❌ Lỗi HTTP {response.status_code}")
            print(f"   Response: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("   ❌ Không thể kết nối đến server!")
        print("   → Hãy chắc chắn server đang chạy: python app_web.py")
        break
    except Exception as e:
        print(f"   ❌ Lỗi: {str(e)}")

print("\n" + "="*80)
print("📊 KẾT QUẢ KIỂM TRA")
print("="*80)
print(f"Số test case: {total}")
print(f"Dự đoán đúng: {correct}")
print(f"Dự đoán sai: {total - correct}")
print(f"Độ chính xác: {(correct/total)*100:.2f}%")

if correct == total:
    print("\n🎉 HOÀN HẢO! Web API dự đoán chính xác 100%!")
elif correct >= total * 0.9:
    print("\n✅ RẤT TỐT! Web API hoạt động chính xác!")
else:
    print("\n⚠️ CẦN KIỂM TRA! Có một số dự đoán sai!")

print("="*80)
