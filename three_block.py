# three_block.py
import math
import torch
import torch.nn.functional as F
from Matrix.Matrix import Matrix as mm

class ThreeBlock:
    """Self‑Attention:
       Q = X·W31 + b31
       R = W32ᵀ·Xᵀ + b32
       A = softmax(Q·R / √d)
       C = X·W33 + b33
       Y = A·C
    """
    def __init__(self, d, device=None):
        self.d      = d
        self.device = device or torch.device("cpu")
        # keys, queries, values 权重
        self.W31 = mm(torch.randn(d, d) * 0.1, device=self.device)
        self.W32 = mm(torch.randn(d, d) * 0.1, device=self.device)
        self.W33 = mm(torch.randn(d, d) * 0.1, device=self.device)
        # 偏置留到 forward 时根据实际行数动态创建
        self.b31 = None
        self.b32 = None
        self.b33 = None
        # 缓存
        self.X   = None
        self.Q   = None
        self.R   = None
        self.A   = None
        self.C   = None

    def forward(self, X:mm):
        # X: (m, d)
        m, d_ = X.shape
        assert d_ == self.d, "输入的最后一维必须等于 d"
        self.X = X

        # 动态初始化偏置
        if self.b31 is None:
            self.b31 = mm(torch.zeros(m, self.d), device=self.device)
            self.b32 = mm(torch.zeros(self.d, m), device=self.device)
            self.b33 = mm(torch.zeros(m, self.d), device=self.device)

        # 1) Q = X·W31 + b31
        self.Q = X.matmul(self.W31) + self.b31       # (m, d)
        # 2) R = W32ᵀ·Xᵀ + b32
        self.R = self.W32.transpose().matmul(X.transpose()) + self.b32  # (d, m)
        # 3) attention scores B = Q·R  → (m,m)
        B = self.Q.matmul(self.R)
        # 4) 软最大 + 缩放
        scale = 1.0 / math.sqrt(self.d)
        B_scaled = mm((B.data * scale), device=self.device)
        self.A = mm(F.softmax(B_scaled.data, dim=1), device=self.device)    # (m,m)
        # 5) V = X·W33 + b33
        self.C = X.matmul(self.W33) + self.b33       # (m, d)
        # 6) 输出
        return self.A.matmul(self.C)                 # (m, d)

    def backward(self, dY:mm, lr):
        X   = self.X                    # (m, d)
        X_T = X.transpose()             # (d, m)
        m, d = dY.shape

        # —— V 段反向 —— #
        # dC = Aᵀ·dY
        dC      = self.A.transpose().matmul(dY)    # (m, d)
        grad_b33= dC                              # (m, d)
        grad_W33= X_T.matmul(dC)                  # (d, d)
        dX_V    = dC.matmul(self.W33.transpose()) # (m, d)

        # —— Attention 段反向 —— #
        # dA = dY·Cᵀ
        dA      = dY.matmul(self.C.transpose())   # (m, m)
        # softmax 反向
        s  = self.A.data                           # (m, m)
        ds = dA.data
        rowdot = (ds * s).sum(dim=1, keepdim=True) # (m,1)
        dB     = mm(s * (ds - rowdot), device=self.device)  # (m,m)
        # 缩放梯度
        dB.data *= (1.0 / math.sqrt(self.d))

        # B = Q·R
        dQ = dB.matmul(self.R.transpose())        # (m, d)
        dR = self.Q.transpose().matmul(dB)        # (d, m)

        grad_b31 = dQ                             # (m, d)
        grad_b32 = dR                             # (d, m)

        grad_W31 = X_T.matmul(dQ)                 # (d, d)
        tmp      = dR.matmul(X)                   # (d, d)
        grad_W32 = tmp.transpose()                # (d, d)

        # —— 更新参数 —— #
        mask31 = (self.W31.data != 0).float()
        mask32 = (self.W32.data != 0).float()
        self.W31.data -= lr * (grad_W31.data * mask31)
        self.W32.data -= lr * (grad_W32.data * mask32)
        self.W33.data -= lr * grad_W33.data
        self.b31.data -= lr * grad_b31.data
        self.b32.data -= lr * grad_b32.data
        self.b33.data -= lr * grad_b33.data

        # —— 链式传给 X —— #
        dX_Q = dQ.matmul(self.W31.transpose())    # (m, d)
        dX_R = dR.transpose().matmul(self.W32)    # (m, d)
        dX   = dX_V + dX_Q + dX_R                 # (m, d)
        return mm(dX.data, device=self.device)
