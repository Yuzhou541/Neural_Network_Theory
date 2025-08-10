# conv_pool.py

import torch
from Matrix.Matrix import Matrix as mm
from CNN.matrixcnn import matrixcnn
from CNN.matrixpool import matrixpool

# 激活及其导数
def ReLU(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x)

def dReLU(x: torch.Tensor) -> torch.Tensor:
    return (x > 0).float()

# 全局变量（仅在首次 forward/backward 时初始化）
Wcnn: mm       = None  # 卷积矩阵
Wpool: mm      = None  # 池化矩阵
b1: mm         = None  # 第一层偏置
b2: mm         = None  # 第二层偏置
X_vec: mm      = None  # 输入展平列向量
A: mm          = None  # 第一层激活输出
Z2: mm         = None  # 第二层线性输出
stored_m: int  = None  # 输入行数 m
stored_n: int  = None  # 输入列数 n

# Adam 状态（原始 Tensor）
m_Wcnn: torch.Tensor  = None
v_Wcnn: torch.Tensor  = None
m_Wpool: torch.Tensor = None
v_Wpool: torch.Tensor = None
m_b1: torch.Tensor    = None
v_b1: torch.Tensor    = None
m_b2: torch.Tensor    = None
v_b2: torch.Tensor    = None
adam_t: int           = 1

# Adam 超参
beta1 = 0.9
beta2 = 0.999
eps   = 1e-8

def one_forward(X: mm, p: int = 2) -> mm:
    """
    前向：  
      X (m,n) → vec (m*n,1)
      Z1 = Wcnn @ vec + b1  
      A  = ReLU(Z1)
      Z2 = Wpool @ A   + b2
      Y  = ReLU(Z2)
    返回 Y (rows2,1)
    """
    global Wcnn, Wpool, b1, b2, X_vec, A, Z2, stored_m, stored_n
    device = X.device

    # 记录输入尺寸
    stored_m, stored_n = X.data.shape

    # (1) 展平
    X_vec = mm(X.data.reshape(-1, 1), device=device)  # (L,1)

    # (2) 初始化卷积矩阵
    if Wcnn is None:
        Wcnn = matrixcnn(stored_m, stored_n, r=2, stride=1, device=device)

    # (3) 初始化偏置 b1
    if b1 is None:
        rows1 = Wcnn.data.shape[0]
        b1 = mm(torch.zeros(rows1, 1, device=device), device=device)

    # (4) 第一层线性 + ReLU
    Z1 = Wcnn.matmul(X_vec) + b1
    A  = Z1.activate(ReLU)  # (rows1,1)

    # (5) 初始化池化矩阵
    rows1 = A.data.shape[0]
    if Wpool is None:
        pool_rows = rows1 // stored_n
        Wpool = matrixpool(pool_rows, stored_n, p, device=device)

    # (6) 初始化偏置 b2
    if b2 is None:
        rows2 = Wpool.data.shape[0]
        b2 = mm(torch.zeros(rows2, 1, device=device), device=device)

    # (7) 第二层线性 + ReLU
    Z2 = Wpool.matmul(A) + b2
    Y  = Z2.activate(ReLU)  # (rows2,1)

    return Y


def one_backward(dY: mm, lr: float):
    """
    反向（Adam，只更新非零元素）：
      dZ2 = dY * dReLU(Z2)
      grad_b2   = dZ2
      grad_Wpool = dZ2 @ A.T
      dA = Wpool.T @ dZ2
      grad_b1   = dA
      grad_Wcnn = dA @ X_vec.T

    然后用 Adam 更新 Wcnn, Wpool, b1, b2（仅更新非零元素）。
    """
    global Wcnn, Wpool, b1, b2, X_vec, A, Z2
    global m_Wcnn, v_Wcnn, m_Wpool, v_Wpool, m_b1, v_b1, m_b2, v_b2, adam_t

    device = dY.device

    # (1) dZ2
    dZ2 = dY.data * dReLU(Z2.data)  # Tensor (rows2,1)

    # (2) grad_b2
    grad_b2 = dZ2                  # Tensor (rows2,1)

    # (3) grad_Wpool
    grad_Wpool = dZ2 @ A.data.t()  # Tensor (rows2, rows1)

    # (4) dA
    dA = Wpool.data.t() @ dZ2      # Tensor (rows1,1)

    # (5) grad_b1
    grad_b1 = dA                   # Tensor (rows1,1)

    # (6) grad_Wcnn
    grad_Wcnn = dA @ X_vec.data.t()  # Tensor (rows1, L)

    # --- 如果是首次 backward，初始化 Adam 动量、二阶矩 ---
    if m_Wcnn is None:
        m_Wcnn   = torch.zeros_like(grad_Wcnn)
        v_Wcnn   = torch.zeros_like(grad_Wcnn)
        m_Wpool  = torch.zeros_like(grad_Wpool)
        v_Wpool  = torch.zeros_like(grad_Wpool)
        m_b1     = torch.zeros_like(grad_b1)
        v_b1     = torch.zeros_like(grad_b1)
        m_b2     = torch.zeros_like(grad_b2)
        v_b2     = torch.zeros_like(grad_b2)

    # --- Adam 更新步骤封装为小函数 ---
    def _adam(param_data, grad, m, v):
        """对 param_data（Tensor）和 grad（Tensor）做 Adam 更新，返回新的 (param_data, m, v)."""
        m_new = beta1 * m + (1 - beta1) * grad
        v_new = beta2 * v + (1 - beta2) * (grad * grad)
        m_hat = m_new / (1 - beta1 ** adam_t)
        v_hat = v_new / (1 - beta2 ** adam_t)
        step = lr * m_hat / (torch.sqrt(v_hat) + eps)
        mask = (param_data != 0).float()
        param_data = param_data - step * mask
        return param_data, m_new, v_new

    # 更新 Wcnn
    Wcnn.data,   m_Wcnn,   v_Wcnn   = _adam(Wcnn.data,   grad_Wcnn,  m_Wcnn,  v_Wcnn)
    # 更新 Wpool
    Wpool.data,  m_Wpool,  v_Wpool  = _adam(Wpool.data,  grad_Wpool, m_Wpool, v_Wpool)
    # 更新 b1
    b1.data,     m_b1,     v_b1     = _adam(b1.data,     grad_b1,    m_b1,    v_b1)
    # 更新 b2
    b2.data,     m_b2,     v_b2     = _adam(b2.data,     grad_b2,    m_b2,    v_b2)

    # 计数器递增
    adam_t += 1

    return grad_Wcnn, grad_Wpool


# 简单测试
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = mm(torch.randn(5, 5, device=device), device=device)

    print("=== Forward before training ===")
    Y = one_forward(X, p=2)
    print(Y.data)

    dY = mm(torch.ones_like(Y.data), device=device)
    grads = one_backward(dY, lr=0.01)
    print("Grad shapes:", [g.shape for g in grads])

    print("=== Forward after one update ===")
    Y2 = one_forward(X, p=2)
    print(Y2.data)
