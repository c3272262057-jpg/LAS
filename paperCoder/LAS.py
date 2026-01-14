import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ====== 添加中文字体支持 ======
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号
# ============================
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import os
import warnings
import random
import sys
import time
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')

SEED = 100


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


set_seed(SEED)

DATA_FILES = [
    r"D:\codes\python\pythonProject\NewDataVolve\FilteredData\F1_A_MSE.csv",
    r"D:\codes\python\pythonProject\NewDataVolve\FilteredData\F11_A_MSE.csv",
    r"D:\codes\python\pythonProject\NewDataVolve\FilteredData\F11_T2_MSE.csv"
]

FEATURE_COLUMNS = [
    'ROPAVG', 'WOBAVG', 'SURFRPM', 'TORQUEAV', 'PUMPAVG', 'RPTHM',
    'APRESM', 'TDEP', 'TVD', 'MSE'
]
GR_COLUMN = 'GRCFM'
TARGET_COLUMN = 'DTS'
DEPTH_COLUMN = 'TDEP'
DTC_COLUMN = 'DTC'
BDC_COLUMN = 'BDCFM'

# 神经网络参数
INPUT_DIM = len(FEATURE_COLUMNS)
EXTRA_DIM = 3
LATENT_DIM = 64
HIDDEN_DIM = 256
LEARNING_RATE = 0.0005
BATCH_SIZE = 128
EPOCHS = 1000
PATIENCE = 200

LR_SCHEDULER_FACTOR = 0.5
LR_SCHEDULER_PATIENCE = 20
LR_SCHEDULER_MIN_LR = 1e-6

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
print(f"固定随机种子: {SEED}")



log_dir = r'D:\codes\python\pythonProject\paper\latent_space\F1_A'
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

def load_data(file_paths):

    all_data = []
    well_names = []

    for file_path in file_paths:
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            well_name = os.path.basename(file_path).replace('_MSE.csv', '')
            df['well_name'] = well_name
            all_data.append(df)
            well_names.append(well_name)
            print(f"✅ 已加载: {well_name} ({len(df)}行)")
        else:
            print(f"⚠️ 文件不存在: {file_path}")

    if not all_data:
        raise FileNotFoundError("未加载任何数据文件")

    return pd.concat(all_data, ignore_index=True), well_names


def prepare_features(data, feature_columns, gr_column, target_column, dtc_column, bdc_column):


    scaled_data = []
    for well_name, well_data in data.groupby('well_name'):
        scaler = StandardScaler()

        scaled_features = scaler.fit_transform(well_data[feature_columns])
        scaled_df = pd.DataFrame(scaled_features, columns=feature_columns)


        scaled_df[gr_column] = well_data[gr_column].values
        scaled_df[dtc_column] = well_data[dtc_column].values
        scaled_df[bdc_column] = well_data[bdc_column].values

        scaled_df['well_name'] = well_name
        scaled_df[target_column] = well_data[target_column].values
        scaled_df[DEPTH_COLUMN] = well_data[DEPTH_COLUMN].values
        scaled_data.append(scaled_df)

    return pd.concat(scaled_data)


# ======================
# 自定义数据集
# ======================
class WellDataset(Dataset):
    def __init__(self, encoder_features, extra_features, dts_target, gr_target=None):

        self.encoder_features = torch.FloatTensor(encoder_features)
        self.extra_features = torch.FloatTensor(extra_features)
        self.dts_target = torch.FloatTensor(dts_target)
        self.gr_target = torch.FloatTensor(gr_target) if gr_target is not None else None

    def __len__(self):
        return len(self.encoder_features)

    def __getitem__(self, idx):
        if self.gr_target is not None:
            return (self.encoder_features[idx], self.extra_features[idx]), self.dts_target[idx], self.gr_target[idx]
        else:
            return (self.encoder_features[idx], self.extra_features[idx]), self.dts_target[idx]




class EnhancedMultiTaskLatentModel(nn.Module):
    def __init__(self, input_dim, latent_dim=64):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, HIDDEN_DIM),
            nn.BatchNorm1d(HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM // 2),
            nn.BatchNorm1d(HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(HIDDEN_DIM // 2, latent_dim)
        )
        self.dts_head = nn.Sequential(
            nn.Linear(latent_dim + EXTRA_DIM, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
        self.gr_head = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, encoder_input, extra_input):

        latent = self.encoder(encoder_input)
        gr_pred = self.gr_head(latent)
        dts_input = torch.cat([latent, extra_input], dim=1)
        dts_pred = self.dts_head(dts_input)

        return dts_pred, gr_pred, latent
class LatentSpaceTrainer:
    def __init__(self, model, device=device):
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []

    def train_multi_task(self, train_loader, val_loader, epochs=EPOCHS, lr=LEARNING_RATE):
        """多任务学习训练"""
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=LR_SCHEDULER_FACTOR,
            patience=LR_SCHEDULER_PATIENCE,
            min_lr=LR_SCHEDULER_MIN_LR
        )

        dts_criterion = nn.MSELoss()
        gr_criterion = nn.MSELoss()

        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(epochs):

            current_lr = optimizer.param_groups[0]['lr']
            self.learning_rates.append(current_lr)

            self.model.train()
            train_dts_loss = 0
            train_gr_loss = 0

            for (encoder_features, extra_features), dts_target, gr_target in train_loader:
                encoder_features = encoder_features.to(self.device)

                dts_target = dts_target.to(self.device)
                gr_target = gr_target.to(self.device)

                optimizer.zero_grad()
                dts_pred, gr_pred, _ = self.model(encoder_features, extra_features)

                dts_loss = dts_criterion(dts_pred.squeeze(), dts_target)
                gr_loss = gr_criterion(gr_pred.squeeze(), gr_target)
                total_loss = dts_loss + 0.3 * gr_loss

                total_loss.backward()
                optimizer.step()

                train_dts_loss += dts_loss.item()
                train_gr_loss += gr_loss.item()

            self.model.eval()
            val_dts_loss = 0
            with torch.no_grad():
                for (encoder_features, extra_features), dts_target, _ in val_loader:
                    encoder_features = encoder_features.to(self.device)
                    extra_features = extra_features.to(self.device)
                    dts_target = dts_target.to(self.device)

                    dts_pred, _, _ = self.model(encoder_features, extra_features)
                    val_dts_loss += dts_criterion(dts_pred.squeeze(), dts_target).item()

            avg_train_loss = train_dts_loss / len(train_loader)
            avg_val_loss = val_dts_loss / len(val_loader)

            self.train_losses.append(avg_train_loss)
            self.val_losses.append(avg_val_loss)


            scheduler.step(avg_val_loss)


            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), 'best_model.pth')
            else:
                patience_counter += 1

            if patience_counter >= PATIENCE:
                print(f"早停在第 {epoch} 轮")
                break

            if epoch % 100 == 0:
                print(
                    f'Epoch {epoch}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, LR: {current_lr:.6f}')


        self.model.load_state_dict(torch.load('best_model.pth'))
        return self.model

    def predict(self, test_loader):
        """预测（增强版）"""
        self.model.eval()
        predictions = []
        latent_codes = []
        targets = []

        with torch.no_grad():
            for batch in test_loader:
                if len(batch) == 3:
                    (encoder_features, extra_features), dts_target, _ = batch
                else:
                    (encoder_features, extra_features), dts_target = batch

                encoder_features = encoder_features.to(self.device)
                extra_features = extra_features.to(self.device)
                dts_target = dts_target.to(self.device)

                dts_pred, _, latent = self.model(encoder_features, extra_features)
                predictions.extend(dts_pred.cpu().numpy().flatten())
                latent_codes.extend(latent.cpu().numpy())
                targets.extend(dts_target.cpu().numpy())

        return np.array(predictions), np.array(latent_codes), np.array(targets)


# ======================
# 预测结果可视化
# ======================
def visualize_predictions(results, log_dir):

    for well, result in results.items():
        y_true = result['y_true']
        y_pred = result['y_pred']
        depth = result['depth']

        plt.figure(figsize=(14, 8))
        plt.plot(depth, y_true, 'b-', label='真实值', linewidth=1.5)
        plt.plot(depth, y_pred, 'r-', label='预测值', linewidth=1.0, alpha=0.7)

        plt.title(f'{well} - 真实值与预测值对比 (RMSE: {result["rmse"]:.4f}, R²: {result["r2"]:.4f})')
        plt.xlabel('深度')
        plt.ylabel('DTS')
        plt.legend()
        plt.grid(True)

        # 确保井目录存在
        well_dir = os.path.join(log_dir, well)
        os.makedirs(well_dir, exist_ok=True)
        save_path = os.path.join(well_dir, f'prediction_{well}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"预测结果图已保存到: {save_path}")



def save_loss_curve(train_losses, val_losses, learning_rates, well_name, log_dir):

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))

    # 损失曲线
    ax1.plot(train_losses, label='训练损失')
    ax1.plot(val_losses, label='验证损失')
    ax1.set_title(f'{well_name} - 训练与验证损失曲线')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('损失值')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(learning_rates, 'g-', label='学习率')
    ax2.set_title(f'{well_name} - 学习率变化曲线')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('学习率')
    ax2.set_yscale('log')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()


    os.makedirs(log_dir, exist_ok=True)
    loss_curve_path = os.path.join(log_dir, f'{well_name}_损失和学习率曲线.png')
    plt.savefig(loss_curve_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"损失和学习率曲线已保存到: {loss_curve_path}")

    return loss_curve_path

def main_latent_space():
    """潜在空间方法主流程（留井法交叉验证）"""

    data, wells = load_data(DATA_FILES)
    print(f"总样本数: {len(data)}")

    results = {}
    # 2. 留井法交叉验证
    for test_well in wells:
        print(f"\n{'=' * 50}")
        print(f"🏁 测试井: {test_well}")
        print(f"{'=' * 50}")

        well_log_dir = os.path.join(log_dir, test_well)
        os.makedirs(well_log_dir, exist_ok=True)


        train_data = data[data['well_name'] != test_well]
        test_data = data[data['well_name'] == test_well]

        print(f"训练井: {train_data['well_name'].nunique()}口, 样本数: {len(train_data)}")
        print(f"测试井: 1口, 样本数: {len(test_data)}")

        # 3. 准备特征
        prepared_train = prepare_features(train_data, FEATURE_COLUMNS, GR_COLUMN, TARGET_COLUMN, DTC_COLUMN, BDC_COLUMN)
        prepared_test = prepare_features(test_data, FEATURE_COLUMNS, GR_COLUMN, TARGET_COLUMN, DTC_COLUMN, BDC_COLUMN)

        extra_cols = [GR_COLUMN, DTC_COLUMN, BDC_COLUMN]


        X_encoder_train = prepared_train[FEATURE_COLUMNS].values
        X_extra_train = prepared_train[extra_cols].values
        y_dts_train = prepared_train[TARGET_COLUMN].values
        y_gr_train = prepared_train[GR_COLUMN].values


        X_encoder_test = prepared_test[FEATURE_COLUMNS].values
        X_extra_test = prepared_test[extra_cols].values
        y_dts_test = prepared_test[TARGET_COLUMN].values
        y_gr_test = prepared_test[GR_COLUMN].values

        train_dataset = WellDataset(X_encoder_train, X_extra_train, y_dts_train, y_gr_train)
        test_dataset = WellDataset(X_encoder_test, X_extra_test, y_dts_test, y_gr_test)

        train_size = int(0.8 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_subset, val_subset = random_split(train_dataset, [train_size, val_size])

        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

        model = EnhancedMultiTaskLatentModel(
            input_dim=INPUT_DIM,
            latent_dim=LATENT_DIM
        )
        trainer = LatentSpaceTrainer(model)

        print("训练潜在空间模型中...")
        trainer.train_multi_task(train_loader, val_loader)

        y_pred, latent_codes, y_true = trainer.predict(test_loader)

        # 11. 评估结果
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)

        print(f"测试结果 - RMSE: {rmse:.4f}, R²: {r2:.4f}")

        # 12. 保存结果
        results[test_well] = {
            'rmse': rmse,
            'r2': r2,
            'y_true': y_true,
            'y_pred': y_pred,
            'latent_codes': latent_codes,
            'depth': prepared_test[DEPTH_COLUMN].values
        }

        # 13. 保存损失曲线和学习率曲线
        save_loss_curve(trainer.train_losses, trainer.val_losses, trainer.learning_rates, test_well, well_log_dir)

        # 14. 保存损失数据到CSV
        loss_df = pd.DataFrame({
            'Epoch': range(1, len(trainer.train_losses) + 1),
            'Training_Loss': trainer.train_losses,
            'Validation_Loss': trainer.val_losses,
            'Learning_Rate': trainer.learning_rates
        })
        loss_csv_path = os.path.join(well_log_dir, f'{test_well}_训练损失和学习率记录.csv')
        loss_df.to_csv(loss_csv_path, index=False)
        print(f"训练损失和学习率记录已保存到: {loss_csv_path}")

        # 15. 保存预测结果到CSV
        results_df = pd.DataFrame({
            'Depth': prepared_test[DEPTH_COLUMN].values,
            'True_DTS': y_true,
            'Predicted_DTS': y_pred
        })
        results_csv_path = os.path.join(well_log_dir, f'{test_well}_预测结果.csv')
        results_df.to_csv(results_csv_path, index=False)
        print(f"预测结果已保存到: {results_csv_path}")

    # 16. 计算整体性能
    total_rmse = np.mean([res['rmse'] for res in results.values()])
    total_r2 = np.mean([res['r2'] for res in results.values()])

    print("\n" + "=" * 60)
    print(f"🌟 整体跨井性能: 平均RMSE = {total_rmse:.4f}, 平均R² = {total_r2:.4f}")
    print("=" * 60)

    # 17. 可视化
    all_latent_codes = np.concatenate([res['latent_codes'] for res in results.values()])
    all_well_labels = np.concatenate([[well] * len(res['latent_codes']) for well, res in results.items()])
    all_dts_values = np.concatenate([res['y_true'] for res in results.values()])

    visualize_predictions(results, log_dir)

    print("\n✅ 所有可视化结果已保存为PNG文件")

    return results


if __name__ == "__main__":
    results = main_latent_space()

    # 关闭日志记录器
    sys.stdout.flush()
    sys.stdout.close()

    # 恢复标准输出
    sys.stdout = sys.stdout.terminal

    print(f"所有日志已保存到: {log_filename}")