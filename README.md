# Asteroid Data Explorer

## Chạy ứng dụng

1. Đặt `dataset.csv` cùng thư mục với `app.py`, hoặc tải CSV trực tiếp trong sidebar.
2. Cài thư viện:

```bash
pip install -r requirements.txt
```

3. Chạy:

```bash
streamlit run app.py
```

## Các trang

- Tổng quan: dữ liệu, kiểu dữ liệu, từ điển cột, thiếu/trùng, thống kê mô tả và kiểm tra logic.
- Phân tích: bộ lọc theo class/neo/pha và các biến số; histogram, bar chart, scatter plot.
- Tương quan: ma trận Pearson và tương quan giữa hai biến.
- Mô hình hồi quy: Linear Regression dự đoán `diameter`, đánh giá bằng MSE, RMSE và R².
- Câu hỏi thống kê: trả lời các câu hỏi mô tả từ dữ liệu.

## Phạm vi

Các bước làm sạch, danh sách biến số và phép tính quỹ đạo bám theo notebook `finaltest.ipynb`.
Phần hồi quy trong notebook mới có import thư viện và xác định các biến `diameter`, `H`, `albedo`;
ứng dụng cụ thể hóa thành mô hình hồi quy với `diameter` là biến mục tiêu và cho phép chọn biến đầu vào.
