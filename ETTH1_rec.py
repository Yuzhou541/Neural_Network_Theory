# ETTH1_rec.py

import os
import glob
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

from rec import rnn_forward, rnn_backward  # 你自己的 BPTT 实现

def load_etth1():
    base = os.path.dirname(__file__)
    pattern = os.path.join(base, 'data', '**', 'ETTh1.csv')
    matches = glob.glob(pattern, recursive=True)
    if not matches:
        raise FileNotFoundError(f"找不到 ETTh1.csv (模式: {pattern})")
    df = pd.read_csv(matches[0], parse_dates=['date'], index_col=0)
    arr = df['OT'].values.reshape(-1, 1)    # (T,1)
    scaler = StandardScaler()
    arr = scaler.fit_transform(arr)
    return torch.tensor(arr, dtype=torch.float32), scaler

def train_etth1():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 超参
    window_size = 24
    horizon     = 1
    lr_rec      = 1e-2    # RNN SGD 学习率
    lr_fc       = 1e-3    # FC Adam 学习率
    epochs      = 200

    # —— 初始化 FC 层 & Adam 状态 —— #
    W_fc   = torch.randn(1, 1, device=device) * 0.01
    b_fc   = torch.zeros(1, 1, device=device)
    m_W    = torch.zeros_like(W_fc)
    v_W    = torch.zeros_like(W_fc)
    m_b    = torch.zeros_like(b_fc)
    v_b    = torch.zeros_like(b_fc)
    t_adam = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # —— 加载数据 —— #
    data, scaler = load_etth1()
    data = data.to(device)           # (T,1)
    T = data.size(0)
    num_windows = T - window_size - horizon + 1

    losses = []

    for ep in range(1, epochs+1):
        epoch_loss = 0.0

        # 在 no_grad 下跑整个训练，防止 Autograd 图累积
        with torch.no_grad():
            for i in range(num_windows):
                # 构造滑窗
                Xi = data[i : i + window_size].reshape(window_size, 1)     # (24,1)
                Yi = data[i + window_size + horizon - 1].reshape(1, 1)     # (1,1)

                # 前向：RNN + FC
                Y_seq, cache = rnn_forward(Xi)       # Y_seq: (24,1)
                h_last = Y_seq[-1].reshape(1,1)      # (1,1)
                Yp     = W_fc.matmul(h_last) + b_fc  # (1,1)

                # MSE Loss
                diff = Yp - Yi
                loss = (diff * diff).mean()
                epoch_loss += loss.item()

                if (i+1) % 200 == 0:
                    print(f"  Epoch {ep:03d}, step {i+1}/{num_windows}, step_loss={loss.item():.6f}")

                # —— 更新 FC（Adam） —— #
                dYp = 2.0 * diff  # (1,1)

                grad_W = dYp.matmul(h_last.transpose(0,1))  # (1,1)
                grad_b = dYp                                # (1,1)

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

                # —— BPTT 更新 RNN —— #
                dY_seq = torch.zeros_like(Y_seq, device=device)  # (24,1)
                dY_seq[-1] = W_fc.t().matmul(dYp).view(-1)       # (1,)
                rnn_backward(Xi, cache, dY_seq, lr_rec)

                # —— 释放中间变量 —— #
                del Xi, Yi, Y_seq, cache, h_last, Yp, diff
                del dYp, grad_W, grad_b, dY_seq

        # 计算并打印本 epoch 的 AMSE（Average MSE）
        avg_loss = epoch_loss / num_windows
        losses.append(avg_loss)
        print(f"Epoch {ep:03d} → AMSE = {avg_loss:.6f}")

        # 清理显存（可选）
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # —— 画图 —— #
    plt.figure(figsize=(6,4))
    plt.plot(losses, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('AMSE')
    plt.title('ETTh1 RNN Training AMSE')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    train_etth1()
