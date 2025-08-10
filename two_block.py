# two_block.py
import torch, math
from Matrix.Matrix import Matrix as mm

class TwoBlock:
    """(X @ W21 + b21) @ (W22ᵀ @ Xᵀ + b22)  / √d"""
    def __init__(self, d, device=None):
        self.d = d
        self.device = device or torch.device("cpu")
        # 权重和偏置
        self.W21 = mm(torch.randn(d, d) * 0.1, device=self.device)
        self.W22 = mm(torch.randn(d, d) * 0.1, device=self.device)
        self.b21 = mm(torch.zeros(d, d), device=self.device)
        self.b22 = mm(torch.zeros(d, d), device=self.device)
        # 缓存
        self.X = None
        self.M1 = None
        self.M2 = None

    def forward(self, X:mm):
        # X: (d, n), 且 n == d 本例中
        self.X = X
        # M1 = X @ W21 + b21  -> (d, d)
        self.M1 = X.matmul(self.W21) + self.b21
        # M2 = W22ᵀ @ Xᵀ + b22 -> (d, d)
        self.M2 = self.W22.transpose().matmul(X.transpose()) + self.b22
        # 输出
        Y = self.M1.matmul(self.M2)  # (d,d)@(d,d)->(d,d)
        scale = 1.0 / math.sqrt(self.d)
        return mm(Y.data * scale, device=self.device)

    def backward(self, dY:mm, lr):
        # dY: (d,d)
        scale = 1.0 / math.sqrt(self.d)
        dY_scaled = mm(dY.data * scale, device=self.device)  # (d,d)

        X = self.X       # (d,d)
        X_T = X.transpose()

        M1 = self.M1     # (d,d)
        M2 = self.M2     # (d,d)

        # —— 1) 计算 M1、M2 的梯度 —— #
        # dM1 = dY_scaled @ M2ᵀ
        dM1 = dY_scaled.matmul(M2.transpose())    # (d,d)
        # dM2 = M1ᵀ @ dY_scaled
        dM2 = M1.transpose().matmul(dY_scaled)    # (d,d)

        # —— 2) 计算偏置梯度并更新 —— #
        grad_b21 = dM1
        grad_b22 = dM2
        self.b21.data -= lr * grad_b21.data
        self.b22.data -= lr * grad_b22.data

        # —— 3) 计算权重梯度并更新 —— #
        # W21: M1 = X @ W21 => grad_W21 = Xᵀ @ dM1
        grad_W21 = X.transpose().matmul(dM1)      # (d,d)
        # W22: M2 = W22ᵀ @ Xᵀ => let Z=Xᵀ, so dW22ᵀ = dM2 @ Zᵀ = dM2 @ X
        #            ∂L/∂W22 = (dW22ᵀ)ᵀ = (dM2 @ X)ᵀ
        tmp = dM2.matmul(X)                       # (d,d)
        grad_W22 = tmp.transpose()                # (d,d)
        self.W21.data -= lr * grad_W21.data
        self.W22.data -= lr * grad_W22.data

        # —— 4) 链式传递到 X —— #
        # dX1 = dM1 @ W21ᵀ
        dX1 = dM1.matmul(self.W21.transpose())   # (d,d)
        # dX2 = (W22 @ dM2ᵀ)ᵀ  （等价于上面推导）
        dX2 = (self.W22.matmul(dM2.transpose())).transpose()  # (d,d)
        return mm((dX1 + dX2).data, device=self.device)
