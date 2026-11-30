# BTCK-KTPM
# Dự đoán giá nhà California Housing bằng Linear Regression (Batch Gradient Descent)

## 1. Cấu trúc kho lưu trữ
* `btck.py`: Mã nguồn cài đặt thuật toán Batch Gradient Descent từ đầu bằng NumPy (kèm chuẩn hóa Z-score, biến đổi logarit, Feature Engineering và điều chuẩn L2).
* `data/california_housing_raw.csv`: Tập dữ liệu gốc (20.640 mẫu, 8 đặc trưng đầu vào và biến mục tiêu `MedHouseVal`).
* `results/`: Bảng tổng hợp các chỉ số đánh giá (`metrics_summary.csv`) và bộ trọng số sau quy đổi (`model_weights.csv`).
* `figures/`: Các biểu đồ chẩn đoán quá trình huấn luyện và đánh giá trên tập Test.

## 2. Kết quả thực nghiệm (Tỷ lệ chia Train/Test = 80:20)
| Tập dữ liệu | MSE | RMSE | MAE | R2 Score | Learning Rate | Epochs | L2 Lambda |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (80%)** | 0.4249 | 0.6519 | 0.4687 | 0.6821 | 0.05 | 2000 | 1.0 |
| **Test (20%)** | 0.4374 | 0.6614 | 0.4756 | 0.6662 | 0.05 | 2000 | 1.0 |

## 3. Biểu đồ trực quan hóa kết quả
### Đường cong hội tụ hàm chi phí (Learning Curve)
![Learning Curve](figures/fig1_learning_curve.png)

### Giá trị thực tế vs. Giá trị dự đoán trên tập Test
![Actual vs Predicted](figures/fig2_actual_vs_predicted.png)

### Biểu đồ phân bố phần dư (Residual Plot)
![Residual Plot](figures/fig3_residual_plot.png)
