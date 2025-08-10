# ele_rec.py

import os
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

from rec import rnn_forward, rnn_backward  # 你的 BPTT 实现

def load_electricity():
    """
    在 data 目录下找到 LD2011_2014.txt，
    用 ';' 分隔，decimal=',' 解析欧式小数，
    取第一列负载，做 StandardScaler 标准化，
    返回 torch.Tensor(data) 和 scaler。
    """
    base = os.path.dirname(__file__)
    fn = os.path.join(base, 'data', 'LD2011_2014.txt')
    if not os.path.exists(fn):
        raise FileNotFoundError(f"找不到电力负载数据文件：{fn}")
    # 不指定 engine，使用默认的 C 引擎
    df = pd.read_csv(
        fn,
        sep=';',
        index_col=0,
        parse_dates=True,
        decimal=','
    )
    # 取第一个站点的负载序列
    arr = df.iloc[:, 0].values.reshape(-1, 1)
    scaler = StandardScaler()
    arr = scaler.fit_transform(arr)
    data = torch.tensor(arr, dtype=torch.float32)
    print(f"Loaded electricity series: length={len(data)}")
    return data, scaler

def train_electricity():
    """
    用自定义 RNN + BPTT 预测电力负载 (window=168, horizon=1)：MSE+Adam。
    每 200 步打印一次 step MSE，每个 epoch 末尾打印 AMSE。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 超参
    window_size = 168
    horizon     = 1
    lr_rec      = 1e-3    # RNN 内部 SGD 学习率
    lr_fc       = 1e-3    # FC 读出层 Adam 学习率
    epochs      = 100

    # 初始化读出层 & Adam 状态
    W_fc   = torch.randn(1, 1, device=device) * 0.01
    b_fc   = torch.zeros(1, 1, device=device)
    m_W    = torch.zeros_like(W_fc)
    v_W    = torch.zeros_like(W_fc)
    m_b    = torch.zeros_like(b_fc)
    v_b    = torch.zeros_like(b_fc)
    t_adam = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # 加载并搬到 device
    data, scaler = load_electricity()        # (T,1)
    data = data.to(device)
    T = data.size(0)
    num_windows = T - window_size - horizon + 1
    print(f"Window={window_size}, windows={num_windows}, device={device}")

    losses = []

    for ep in range(1, epochs+1):
        epoch_loss = 0.0

        # no_grad 确保旧图释放
        with torch.no_grad():
            for i in range(num_windows):
                # 构造滑窗输入 Xi, 真实值 Yi
                Xi = data[i : i + window_size].reshape(window_size, 1)  # (168,1)
                Yi = data[i + window_size + horizon - 1].reshape(1, 1)  # (1,1)

                # 前向：RNN + FC
                Y_seq, cache = rnn_forward(Xi)        # Y_seq: (168,1)
                h_last = Y_seq[-1].reshape(1,1)       # (1,1)
                Yp     = W_fc.matmul(h_last) + b_fc   # (1,1)

                # MSE 且累加
                diff = Yp - Yi
                loss = (diff * diff).mean()
                epoch_loss += loss.item()

                # 每200步打印一次
                if (i+1) % 200 == 0:
                    print(f"  Epoch {ep:03d}, step {i+1}/{num_windows}, step MSE={loss.item():.6f}")

                # —— 更新读出层（Adam） —— #
                dYp = 2.0 * diff                         # grad of MSE
                grad_W = dYp.matmul(h_last.t())          # (1,1)
                grad_b = dYp                             # (1,1)

                t_adam += 1
                # W_fc
                m_W = beta1*m_W + (1-beta1)*grad_W
                v_W = beta2*v_W + (1-beta2)*(grad_W*grad_W)
                mW_hat = m_W / (1 - beta1**t_adam)
                vW_hat = v_W / (1 - beta2**t_adam)
                W_fc.data -= lr_fc * mW_hat / (torch.sqrt(vW_hat) + eps)

                # b_fc
                m_b = beta1*m_b + (1-beta1)*grad_b
                v_b = beta2*v_b + (1-beta2)*(grad_b*grad_b)
                mb_hat = m_b / (1 - beta1**t_adam)
                vb_hat = v_b / (1 - beta2**t_adam)
                b_fc.data -= lr_fc * mb_hat / (torch.sqrt(vb_hat) + eps)

                # —— BPTT 更新 RNN（自带 SGD） —— #
                dY_seq = torch.zeros_like(Y_seq, device=device)  # (168,1)
                # 只有最后一步有梯度
                dY_seq[-1] = W_fc.t().matmul(dYp).view(-1)
                rnn_backward(Xi, cache, dY_seq, lr_rec)

                # 清理
                del Xi, Yi, Y_seq, cache, h_last, Yp, diff
                del dYp, grad_W, grad_b, dY_seq

        # Epoch 完成，计算 AMSE
        amse = epoch_loss / num_windows
        losses.append(amse)
        print(f"Epoch {ep:03d} → AMSE = {amse:.6f}")

        # 清理显存
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # 画训练曲线
    plt.figure(figsize=(6,4))
    plt.plot(losses, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('AMSE')
    plt.title('Electricity Load RNN Training')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    train_electricity()
