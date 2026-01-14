import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import os



data_path = r"D:\codes\python\pythonProject\data2026.1.12\unified_model_all_results.csv"
save_path = r"D:\codes\python\pythonProject\paper\Logistic\predictions_vs.csv"

dts_col = "DTS"
depth_col = "DEPTH"

feature_cols = [
    "ROPAVG", "WOBAVG", "SURFRPM", "TORQUEAV", "PUMPAVG", "RPTHM",
    "APRESM", "MSE", "TVD", "TDEP"
]



df = pd.read_csv(data_path, encoding="gbk")
df = df[[depth_col, dts_col] + feature_cols]
df = df.dropna().reset_index(drop=True)

dts = df[dts_col].values
vs = 304.8 / dts

X = df[feature_cols].values
y = vs
depth = df[depth_col].values


scaler = StandardScaler()
X = scaler.fit_transform(X)

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)


r2 = r2_score(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))

print("========== Vs Regression (km/s) ==========")
print(f"R²   = {r2:.4f}")
print(f"RMSE = {rmse:.4f} km/s")


result = pd.DataFrame({
    "DEPTH": depth,
    "Vs_true": y,
    "Vs_pred": y_pred
})

os.makedirs(os.path.dirname(save_path), exist_ok=True)
result.to_csv(save_path, index=False)

print(f"\n预测结果已保存到: {save_path}")
