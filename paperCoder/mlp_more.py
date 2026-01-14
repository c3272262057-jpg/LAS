import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import matplotlib
import sys
import os
import time

# -------------------------- 设置随机种子 --------------------------
seed = 100
torch.manual_seed(seed)
np.random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# -------------------------- 设置日志记录 --------------------------

log_dir = r'D:\codes\python\pythonProject\paper\MLP_More_lwd_工参\F11_T2'
os.makedirs(log_dir, exist_ok=True)


timestamp = time.strftime("%Y%m%d_%H%M%S")
log_filename = os.path.join(log_dir, f"训练日志_{timestamp}.txt")

class Logger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()



sys.stdout = Logger(log_filename)


matplotlib.use('Agg')

plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

# -------------------------- 数据加载与预处理 --------------------------

train_files = [
    r"D:\codes\python\pythonProject\NewDataVolve\FilteredData\F11_A_MSE.csv",
    r"D:\codes\python\pythonProject\NewDataVolve\FilteredData\F1_A_MSE.csv"
]
test_file = r"D:\codes\python\pythonProject\NewDataVolve\FilteredData\F11_T2_MSE.csv"


selected_features = [
    'TDEP', 'TVD', 'GRCFM', 'DTC', 'BDCFM','ROPAVG', 'WOBAVG', 'SURFRPM', 'TORQUEAV', 'PUMPAVG', 'RPTHM',
    'APRESM', 'MSE'
]
target = 'DTS'
depth_feature = 'TDEP'


def load_and_clean(filepath, selected_features, target, depth_feature):

    df = pd.read_csv(filepath)

    df_clean = df.dropna(subset=[target]).copy()
    for col in selected_features + [depth_feature]:
        if pd.api.types.is_numeric_dtype(df_clean[col]):
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())
    return df_clean


df_train_list = []
for train_file in train_files:
    df_train_part = load_and_clean(train_file, selected_features, target, depth_feature)
    df_train_list.append(df_train_part)
    print(f"训练文件 {train_file} 样本数: {len(df_train_part)}")

# 合并所有训练数据
df_train = pd.concat(df_train_list, ignore_index=True)
print(f"训练集总样本数: {len(df_train)}")

# 加载测试数据
df_test = load_and_clean(test_file, selected_features, target, depth_feature)
print(f"测试集样本数: {len(df_test)}")


X_train = df_train[selected_features].values
y_train = df_train[target].values
depth_train = df_train[depth_feature].values

X_test = df_test[selected_features].values
y_test = df_test[target].values
depth_test = df_test[depth_feature].values

# 标准化
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

X_test_scaled = scaler_X.transform(X_test)
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32).unsqueeze(1)

X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test_scaled, dtype=torch.float32).unsqueeze(1)


train_generator = torch.Generator().manual_seed(seed)

# 构建 DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    generator=train_generator
)

test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)  # 测试集不打乱


# -------------------------- 构建 PyTorch 模型 --------------------------
class DTSPredictor(nn.Module):
    def __init__(self, input_dim):
        super(DTSPredictor, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.model(x)



input_dim = X_train.shape[1]
model = DTSPredictor(input_dim)
print("\n模型结构:")
print(model)

# -------------------------- 模型训练--------------------------
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

train_losses = []
val_losses = []


patience = 200
min_delta = 0.001
best_val_loss = float('inf')
counter = 0
best_model_state = None

epochs = 500
for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    train_pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
    for batch_X, batch_y in train_pbar:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * batch_X.size(0)
        train_pbar.set_postfix({"batch_loss": f"{loss.item():.6f}"})

    train_epoch_loss = running_loss / len(train_loader.dataset)
    train_losses.append(train_epoch_loss)

    model.eval()
    val_running_loss = 0.0
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            val_running_loss += loss.item() * batch_X.size(0)

    val_epoch_loss = val_running_loss / len(test_loader.dataset)
    val_losses.append(val_epoch_loss)

    print(f"Epoch {epoch + 1}/{epochs} | "
          f"训练损失: {train_epoch_loss:.6f} | "
          f"验证损失: {val_epoch_loss:.6f}")

    # -------------------------- 早停机制检查 --------------------------

    if val_epoch_loss < best_val_loss - min_delta:
        print(f"验证损失改善: {best_val_loss:.6f} -> {val_epoch_loss:.6f}, 重置计数器")
        best_val_loss = val_epoch_loss
        counter = 0

        best_model_state = model.state_dict().copy()
    else:
        counter += 1
        print(f"验证损失未改善 ({counter}/{patience})")


    if counter >= patience:
        print(f"\n早停: 连续 {patience} 个epoch验证损失未改善")

        model.load_state_dict(best_model_state)
        break

# -------------------------- 模型评估 --------------------------
model.eval()
with torch.no_grad():
    y_pred_scaled = model(X_test_tensor).numpy().flatten()


y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
y_test_original = scaler_y.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()


mse = mean_squared_error(y_test_original, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_original, y_pred)

print(f"\n=== 模型评估指标 ===")
print(f"测试集均方误差（MSE）：{mse:.4f}")
print(f"测试集均方根误差（RMSE）：{rmse:.4f}")
print(f"决定系数（R²）：{r2:.4f}")

# -------------------------- 可视化结果 --------------------------

plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='训练损失（MSE）')
plt.plot(val_losses, label='验证损失（MSE）')
plt.title('训练与验证损失曲线')
plt.xlabel('Epoch（迭代次数）')
plt.ylabel('损失值（MSE）')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
loss_curve_path = os.path.join(log_dir, '损失曲线_PyTorch4.png')
plt.savefig(loss_curve_path, dpi=300)
print(f"\n损失曲线已保存到：{loss_curve_path}")
plt.close()

sorted_indices = np.argsort(depth_test)
depth_test_sorted = depth_test[sorted_indices].flatten()
y_test_sorted = y_test_original[sorted_indices].flatten()
y_pred_sorted = y_pred[sorted_indices].flatten()

plt.figure(figsize=(12, 8))
plt.plot(depth_test_sorted, y_test_sorted, label='真实DTS值', color='blue', linewidth=2)
plt.plot(depth_test_sorted, y_pred_sorted, label='预测DTS值', color='red', linewidth=2)
plt.title('横波速度预测结果（深度 vs 横波速度）')
plt.xlabel('深度（TDEP）')
plt.ylabel('横波速度（DTS）')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
prediction_path = os.path.join(log_dir, '横波速度预测结果_PyTorch4.png')
plt.savefig(prediction_path, dpi=300)  # 修复：dpi=300 而不是 d极=300
print(f"预测结果图已保存到：{prediction_path}")
plt.close()


plt.figure(figsize=(8, 8))
plt.scatter(y_test_original, y_pred, alpha=0.6)
# 绘制理想拟合线（y=x）
plt.plot([y_test_original.min(), y_test_original.max()],
         [y_test_original.min(), y_test_original.max()],
         'r--', label='理想拟合线')
plt.title('真实值 vs 预测值')
plt.xlabel('真实DTS值')
plt.ylabel('预测DTS值')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
scatter_path = os.path.join(log_dir, '真实值vs预测值_PyTorch4.png')
plt.savefig(scatter_path, dpi=300)
print(f"真实值vs预测值散点图已保存到：{scatter_path}")

# -------------------------- 保存结果 --------------------------

loss_df = pd.DataFrame({
    'Epoch': range(1, len(train_losses) + 1),
    'Training_Loss': train_losses,
    'Validation_Loss': val_losses
})
loss_csv_path = os.path.join(log_dir, '训练损失记录.csv')
loss_df.to_csv(loss_csv_path, index=False)
print(f"\n训练损失记录已保存到：{loss_csv_path}")


results_df = pd.DataFrame({
    'Depth': depth_test,
    'True_DTS': y_test_original,
    'Predicted_DTS': y_pred
})

results_df = results_df.sort_values(by='Depth')
results_csv_path = os.path.join(log_dir, '预测结果.csv')
results_df.to_csv(results_csv_path, index=False)
print(f"预测结果已保存到：{results_csv_path}")


metrics_df = pd.DataFrame({
    'Metric': ['MSE', 'RMSE', 'R2'],
    'Value': [mse, rmse, r2]
})
metrics_csv_path = os.path.join(log_dir, '评估指标.csv')
metrics_df.to_csv(metrics_csv_path, index=False)
print(f"评估指标已保存到：{metrics_csv_path}")

print("\n=== 所有数据已保存 ===")

# --------------------------关闭日志记录器 --------------------------

sys.stdout.flush()
sys.stdout.close()

sys.stdout = sys.stdout.terminal

print(f"所有日志已保存到: {log_filename}")