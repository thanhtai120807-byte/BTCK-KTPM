import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

# Tạo sẵn cấu trúc thư mục xuất tài nguyên cho GitHub / Google Drive
os.makedirs("data", exist_ok=True)
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ==============================================================================
# 1. ĐỌC DỮ LIỆU & KỸ THUẬT ĐẶC TRƯNG (FEATURE ENGINEERING)
# ==============================================================================
housing = fetch_california_housing(as_frame=True)
df = housing.frame.copy()

# Lưu tập dữ liệu gốc ra CSV để đính kèm vào kho lưu trữ công khai
df.to_csv("data/california_housing_raw.csv", index=False)

# Khử độ lệch phải (Skewness) cho các biến có ngoại lai lớn
skewed_cols = ["Population", "AveRooms", "AveBedrms", "AveOccup"]
for col in skewed_cols:
    df[col] = np.log1p(df[col])

# Tạo đặc trưng miền dữ liệu (Domain Features)
df["BedrmsRatio"] = df["AveBedrms"] / (df["AveRooms"] + 1e-5)
df["IncomePerPerson"] = df["MedInc"] / (df["AveOccup"] + 1e-5)
# Khoảng cách tới 2 trung tâm kinh tế lớn: San Francisco & Los Angeles
df["Dist_SF"] = np.sqrt((df["Latitude"] - 37.77) ** 2 + (df["Longitude"] + 122.42) ** 2)
df["Dist_LA"] = np.sqrt((df["Latitude"] - 34.05) ** 2 + (df["Longitude"] + 118.24) ** 2)

target_col = "MedHouseVal"
features = [col for col in df.columns if col != target_col]

X = df[features].values
y = df[target_col].values

# ==============================================================================
# 2. CHIA DỮ LIỆU 8:2 THEO CHUẨN (CÓ XÁO TRỘN DỮ LIỆU ĐỊA LÝ)
# ==============================================================================
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=True, random_state=42
)

print("===== KET QUA CHIA DU LIEU 8:2 =====")
print(f"Du lieu huan luyen: {x_train.shape}")
print(f"Du lieu kiem tra:   {x_test.shape}")

# ==============================================================================
# 3. CHUẨN HÓA Z-SCORE CHỈ TRÊN TẬP TRAIN (CHỐNG DATA LEAKAGE)
# ==============================================================================
num_features = len(features)
means = np.mean(x_train, axis=0)
stds = np.std(x_train, axis=0)

x_train_scaled = (x_train - means) / stds

# ==============================================================================
# 4. CÁC HÀM BATCH GRADIENT DESCENT (VECTOR HÓA NUMPY + L2 REGULARIZATION)
# ==============================================================================
def predict_batch(X_mat, w, b):
    return np.dot(X_mat, w) + b

def compute_cost(X_mat, y_true, w, b, l2_lambda=0.0):
    m = len(y_true)
    y_hat = predict_batch(X_mat, w, b)
    mse_half = (1 / (2 * m)) * np.sum((y_hat - y_true) ** 2)
    l2_penalty = (l2_lambda / (2 * m)) * np.sum(w ** 2)
    return mse_half + l2_penalty

def compute_batch_gradient(X_mat, y_true, w, b, l2_lambda=0.0):
    m = len(y_true)
    y_hat = predict_batch(X_mat, w, b)
    error = y_hat - y_true
    dw = (1 / m) * np.dot(X_mat.T, error) + (l2_lambda / m) * w
    db = (1 / m) * np.sum(error)
    return dw, db

def update_parameters(w, b, dw, db, lr):
    # Cập nhật đồng thời (Simultaneous update)
    new_w = w - lr * dw
    new_b = b - lr * db
    return new_w, new_b

def evaluate_model(X_mat, y_true, w, b):
    predictions = predict_batch(X_mat, w, b)
    errors = predictions - y_true
    sse = np.sum(errors ** 2)
    mse = sse / len(y_true)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(errors))
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (sse / sst)
    return mse, rmse, mae, r2, predictions

# ==============================================================================
# 5. HUẤN LUYỆN MÔ HÌNH & LƯU LỊCH SỬ LOSS
# ==============================================================================
w = np.zeros(num_features)
b = 0.0
lr = 0.05
epochs = 2000
l2_lambda = 1.0  # Hệ số điều chuẩn Ridge chống đa cộng tuyến

loss_history = []

for epoch in range(1, epochs + 1):
    cost = compute_cost(x_train_scaled, y_train, w, b, l2_lambda)
    loss_history.append(cost)
    dw, db = compute_batch_gradient(x_train_scaled, y_train, w, b, l2_lambda)
    w, b = update_parameters(w, b, dw, db, lr)

# ==============================================================================
# 6. QUY ĐỔI BỘ THAM SỐ VỀ KHÔNG GIAN ĐẶC TRƯNG TRƯỚC KHI SCALE
# ==============================================================================
w_final = w / stds
b_final = b - np.sum(w * means / stds)

print("\n===== THAM SO MO HINH (SAU QUY DOI) =====")
weights_df = pd.DataFrame({"Feature": features, "Weight": w_final})
for idx, row in weights_df.iterrows():
    print(f"w{idx + 1:02d} ({row['Feature']:<16}): {row['Weight']:.6f}")
print(f"b   (Bias)            : {b_final:.6f}")

# Lưu bảng trọng số ra CSV
weights_df.loc[len(weights_df)] = ["Bias (b)", b_final]
weights_df.to_csv("results/model_weights.csv", index=False)

# ==============================================================================
# 7. ĐÁNH GIÁ TRÊN CẢ TẬP TRAIN VÀ TẬP TEST & XUẤT BẢNG SỐ LIỆU
# ==============================================================================
train_mse, train_rmse, train_mae, train_r2, _ = evaluate_model(
    x_train, y_train, w_final, b_final
)
test_mse, test_rmse, test_mae, test_r2, y_test_pred = evaluate_model(
    x_test, y_test, w_final, b_final
)

metrics_df = pd.DataFrame({
    "Dataset": ["Train (80%)", "Test (20%)"],
    "MSE": [round(train_mse, 4), round(test_mse, 4)],
    "RMSE": [round(train_rmse, 4), round(test_rmse, 4)],
    "MAE": [round(train_mae, 4), round(test_mae, 4)],
    "R2_Score": [round(train_r2, 4), round(test_r2, 4)],
    "Learning_Rate": [lr, lr],
    "Epochs": [epochs, epochs],
    "L2_Lambda": [l2_lambda, l2_lambda]
})

print("\n===== TONG HOP KET QUA DANH GIA =====")
print(metrics_df.to_string(index=False))
metrics_df.to_csv("results/metrics_summary.csv", index=False)

# ==============================================================================
# 8. XUẤT HÌNH ẢNH CHẨN ĐOÁN (300 DPI) CHO BÁO CÁO & GITHUB/DRIVE
# ==============================================================================
# Hình 1: Đường cong hội tụ hàm chi phí (Learning Curve)
plt.figure(figsize=(8, 5))
plt.plot(range(1, epochs + 1), loss_history, color="#1f77b4", linewidth=2)
plt.title("Learning Curve - Batch Gradient Descent (California Housing)")
plt.xlabel("Epoch")
plt.ylabel("Cost J(w, b)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("figures/fig1_learning_curve.png", dpi=300)
plt.close()

# Hình 2: Giá trị thực tế vs. Giá trị dự đoán trên tập Test
plt.figure(figsize=(7, 7))
plt.scatter(y_test, y_test_pred, alpha=0.3, s=12, color="#2ca02c", label="Test Samples")
plt.plot([0, 5.2], [0, 5.2], color="red", linestyle="--", linewidth=2, label="Ideal Fit (y = y_hat)")
plt.title("Actual vs. Predicted House Value (Test Set)")
plt.xlabel("Actual MedHouseVal ($100,000)")
plt.ylabel("Predicted MedHouseVal ($100,000)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()

plt.savefig("figures/fig2_actual_vs_predicted.png", dpi=300)
plt.close()

# Hình 3: Biểu đồ phần dư (Residual Plot)
residuals = y_test - y_test_pred
plt.figure(figsize=(8, 5))
plt.scatter(y_test_pred, residuals, alpha=0.3, s=12, color="#ff7f0e")
plt.axhline(0, color="red", linestyle="--", linewidth=2)
plt.title("Residual Plot on Test Set")
plt.xlabel("Predicted MedHouseVal ($100,000)")
plt.ylabel("Residuals (y - y_hat)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("figures/fig3_residual_plot.png", dpi=300)
plt.close()

print("\nDa xuat xong toan bo du lieu, bang so lieu (.csv) va hinh anh (.png)!")
from sklearn.datasets import fetch_california_housing
