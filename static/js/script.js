document.addEventListener('DOMContentLoaded', function () {
    const form = document.getElementById('mushroomForm');
    const resultSection = document.getElementById('resultSection');
    const errorSection = document.getElementById('errorSection');

    // Form submission
    if (form) {
        form.addEventListener('submit', handleSubmit);
    }

    async function handleSubmit(e) {
        e.preventDefault();

        // Lấy dữ liệu form
        const formData = new FormData(form);
        const data = Object.fromEntries(formData);

        // Validate all fields
        const fields = ['gill-color', 'ring-type', 'population', 'gill-spacing', 'gill-size', 'odor', 'stalk-root'];
        const missing = fields.filter(f => !data[f]);
        
        if (missing.length > 0) {
            showError(`Vui lòng điền tất cả các trường: ${missing.join(', ')}`);
            return;
        }

        try {
            // Gửi request
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(data)
            });

            const result = await response.json();

            if (!response.ok) {
                showError(result.error || 'Lỗi khi dự đoán');
                return;
            }

            // Hiển thị kết quả
            displayResult(result);
        } catch (error) {
            showError('Lỗi kết nối: ' + error.message);
        }
    }

    function displayResult(result) {
        try {
            const resultIcon = document.getElementById('resultIcon');
            const resultTitle = document.getElementById('resultTitle');
            const resultText = document.getElementById('resultText');
            const confidenceFill = document.getElementById('confidenceFill');
            const confidencePercent = document.getElementById('confidencePercent');

            // Hiển thị dựa trên class (không hiển thị result text nữa)
            if (result.class === 'edible') {
                resultIcon.textContent = '✅';
                resultTitle.textContent = 'NẤM ĂN ĐƯỢC';
                resultTitle.style.color = '#10b981';
                resultText.textContent = 'Loại nấm này an toàn để ăn';
                resultText.style.color = '#10b981';
            } else {
                resultIcon.textContent = '☠️';
                resultTitle.textContent = 'NẤM ĐỘC';
                resultTitle.style.color = '#ef4444';
                resultText.textContent = 'NGUY HIỂM - Tuyệt đối không ăn!';
                resultText.style.color = '#ef4444';
            }
            
            // Update confidence bar
            const confidence = Math.round(result.confidence);
            confidenceFill.style.width = confidence + '%';
            
            // Màu confidence bar dựa trên kết quả
            if (result.class === 'edible') {
                confidenceFill.style.backgroundColor = '#10b981'; // Xanh cho ăn được
            } else {
                confidenceFill.style.backgroundColor = '#ef4444'; // Đỏ cho độc
            }
            
            confidencePercent.textContent = confidence + '%';

            // Show result section, hide error
            resultSection.style.display = 'block';
            errorSection.style.display = 'none';
            
            // Scroll to result
            resultSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        } catch (err) {
            console.error('Error in displayResult:', err);
            showError('Lỗi hiển thị kết quả: ' + err.message);
        }
    }

    function showError(message) {
        const errorMessage = document.getElementById('errorMessage');
        errorMessage.textContent = message;
        errorSection.style.display = '';
        resultSection.style.display = 'none';
    }
});
