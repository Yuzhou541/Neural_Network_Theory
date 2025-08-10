# ele_pytorch.py

import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# 1) 数据集
class ElectricityDataset(Dataset):
    def __init__(self, series: torch.Tensor, window_size: int, horizon: int = 1):
        """
        series: Tensor of shape (T, 1)
        window_size: 用多少步作为输入
        horizon: 预测步长，默认为1
        """
        self.series = series
        self.window = window_size
        self.horizon = horizon
        self.total = series.size(0) - window_size - horizon + 1

    def __len__(self):
        return self.total

    def __getitem__(self, idx):
        x = self.series[idx : idx + self.window]          # (window,1)
        y = self.series[idx + self.window + self.horizon - 1]  # (1,)
        return x, y

def load_electricity(window_size=168):
    fn = os.path.join('data', 'LD2011_2014.txt')
    if not os.path.exists(fn):
        raise FileNotFoundError(f"找不到数据：{fn}")
    # 默认 C 引擎，decimal=',' 解析欧式小数
    df = pd.read_csv(fn,
                     sep=';',
                     index_col=0,
                     parse_dates=True,
                     decimal=',')
    # 取第一列
    arr = df.iloc[:,0].values.reshape(-1,1).astype('float32')
    scaler = StandardScaler()
    arr = scaler.fit_transform(arr)
    data = torch.from_numpy(arr)  # (T,1)
    return data, scaler

# 2) 模型
class RNNRegressor(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size,
                          num_layers, batch_first=True,
                          nonlinearity='tanh')
        self.fc  = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (B, window, 1)
        out, _ = self.rnn(x)      # out: (B, window, hidden)
        h_n   = out[:, -1, :]     # 取最后一步 (B, hidden)
        y     = self.fc(h_n)      # (B,1)
        return y

# 3) 训练逻辑
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    window = 168
    horizon = 1

    # 加载
    series, scaler = load_electricity(window)
    print("Loaded series length:", series.size(0))
    ds = ElectricityDataset(series, window, horizon)
    loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=2)

    # 构建模型
    model = RNNRegressor(input_size=1, hidden_size=32, num_layers=1).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

    epochs = 20
    history = []

    for ep in range(1, epochs+1):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb)        # (B,1)
            loss  = criterion(preds, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)

        amse = total_loss / len(ds)
        history.append(amse)
        print(f"Epoch {ep:02d} → AMSE: {amse:.6f}")

    # 4) 画图
    plt.figure(figsize=(6,4))
    plt.plot(history, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('AMSE')
    plt.title('Electricity Load Prediction')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    train()
