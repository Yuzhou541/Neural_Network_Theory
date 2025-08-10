# ETTH1_rnn.py

import os
import glob
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# ----------------------------
# 1) 数据加载与预处理
# ----------------------------
def load_etth1():
    """
    在 data 目录中递归查找 ETTh1.csv，
    读取 'OT' 列并做 StandardScaler 归一化，
    返回 Tensor(shape [T,1]) 和 scaler。
    """
    base = os.path.dirname(__file__)
    pattern = os.path.join(base, 'data', '**', 'ETTh1.csv')
    matches = glob.glob(pattern, recursive=True)
    if not matches:
        raise FileNotFoundError(f"找不到 ETTh1.csv (模式: {pattern})")
    csv_path = matches[0]

    df = pd.read_csv(csv_path, parse_dates=['date'], index_col=0)
    series = df['OT'].values.reshape(-1, 1)      # (T,1)
    scaler = StandardScaler()
    series = scaler.fit_transform(series)       # 标准化
    data = torch.tensor(series, dtype=torch.float32)
    return data, scaler

class WindowDataset(Dataset):
    """滑动窗口数据集：给定 window_size 和 horizon=1"""
    def __init__(self, series: torch.Tensor, window_size: int = 24):
        self.series = series
        self.window_size = window_size
        self.n_samples = series.size(0) - window_size
    def __len__(self):
        return self.n_samples
    def __getitem__(self, idx):
        # X: [window_size,1], y: [1]
        x = self.series[idx : idx + self.window_size]
        y = self.series[idx + self.window_size]
        return x, y

# ----------------------------
# 2) 模型定义：RNN + FC
# ----------------------------
class RNNPredictor(nn.Module):
    def __init__(self, input_size=1, hidden_size=16, num_layers=1):
        super().__init__()
        # batch_first=True, 输入维度 (B, seq, input_size)
        self.rnn = nn.RNN(input_size, hidden_size,
                          num_layers, batch_first=True)
        self.fc  = nn.Linear(hidden_size, 1)
    def forward(self, x):
        # x: (B, seq, 1)
        out, _ = self.rnn(x)        # out: (B, seq, hidden_size)
        h_n   = out[:, -1, :]       # 取最后一个时间步 (B, hidden_size)
        y     = self.fc(h_n)        # (B,1)
        return y

# ----------------------------
# 3) 训练与可视化
# ----------------------------
def train_etth1():
    # 超参
    window_size = 24
    lr          = 1e-3
    epochs      = 200
    batch_size  = 64

    # 加载数据
    data, scaler = load_etth1()               # data: (T,1)
    dataset = WindowDataset(data, window_size)
    loader  = DataLoader(dataset,
                         batch_size=batch_size,
                         shuffle=True,
                         drop_last=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RNNPredictor(input_size=1, hidden_size=16).to(device)
    criterion = nn.MSELoss()
    # 用最朴素的梯度下降（SGD，无动量）
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    training_losses = []

    for ep in range(1, epochs+1):
        model.train()
        epoch_loss = 0.0

        for batch_idx, (x, y) in enumerate(loader, start=1):
            # to device & reshape
            x = x.to(device)         # (B, window_size, 1)
            y = y.to(device)         # (B, 1)

            optimizer.zero_grad()
            y_pred = model(x)
            loss   = criterion(y_pred, y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * x.size(0)

            # 每 200 个 batch 打印一次
            if batch_idx % 200 == 0:
                print(f"  Epoch {ep:03d}, "
                      f"batch {batch_idx}/{len(loader)}, "
                      f"step_loss={loss.item():.6f}")

        avg_loss = epoch_loss / len(dataset)
        training_losses.append(avg_loss)

        if ep == 1 or ep % 20 == 0:
            print(f"Epoch {ep:03d} → Avg MSE Loss = {avg_loss:.6f}")

    # 绘制训练曲线
    plt.figure(figsize=(6,4))
    plt.plot(training_losses, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('ETTh1 RNN Training Loss (SGD)')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    train_etth1()
