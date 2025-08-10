# rec.py

import torch
from Matrix.Matrix import Matrix as mm
from RNN.matrixrnn import matrixrnn

# activation and its derivative
def tanh(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(x)

def dtanh(x: torch.Tensor) -> torch.Tensor:
    return 1 - torch.tanh(x)**2

# globals: the RNN matrix, the bias, and Adam state for W_xh, W_hh and b
Mrnn: matrixrnn      = None
b: torch.Tensor      = None

m_xh: torch.Tensor   = None
v_xh: torch.Tensor   = None
m_hh: torch.Tensor   = None
v_hh: torch.Tensor   = None
m_b: torch.Tensor    = None
v_b: torch.Tensor    = None
adam_t: int          = 0

# Adam hyperparams
beta1, beta2, eps = 0.9, 0.999, 1e-8

def rnn_forward(X: torch.Tensor):
    """
    X: (m, n)  m=sequence length, n=feature dim
    returns:
      Y = tanh(R @ X + b)  shape (m, n)
      Z_lin = R @ X + b    shape (m, n)
    """
    global Mrnn, b
    global m_xh, v_xh, m_hh, v_hh, m_b, v_b, adam_t

    device = X.device
    m, n = X.shape

    # first-time initialization
    if Mrnn is None:
        Mrnn = matrixrnn(m, device=device)
        b     = torch.zeros((m, n), device=device)

        # Adam buffers
        m_xh = torch.zeros_like(Mrnn.W_xh.data)
        v_xh = torch.zeros_like(Mrnn.W_xh.data)
        m_hh = torch.zeros_like(Mrnn.W_hh.data)
        v_hh = torch.zeros_like(Mrnn.W_hh.data)
        m_b  = torch.zeros_like(b)
        v_b  = torch.zeros_like(b)
        adam_t = 0

    # rebuild the big R matrix from updated scalars
    Mrnn.rebuild()
    R = Mrnn.data   # (m, m)

    # forward
    Z_lin = R.matmul(X) + b    # (m, n)
    Y     = tanh(Z_lin)        # (m, n)
    return Y, Z_lin

def rnn_backward(X: torch.Tensor,
                 Z_lin: torch.Tensor,
                 dY: torch.Tensor,
                 lr: float):
    """
    BPTT through the unfolded RNN:
      - bias b : grad_b = dZ
      - R       : grad_R = dZ @ X^T
      - from grad_R compute dW_xh, dW_hh
      - Adam update for W_xh, W_hh and b
    """
    global Mrnn, b
    global m_xh, v_xh, m_hh, v_hh, m_b, v_b, adam_t

    device = X.device
    m, n = X.shape

    # (1) dZ = dY * tanh'(Z_lin)
    dZ = dY * dtanh(Z_lin)  # (m, n)

    # (2) grad_b
    grad_b = dZ            # (m, n)

    # (3) grad_R = dZ @ X^T
    grad_R = dZ.matmul(X.t())  # (m, m)

    # (4) extract scalar parameters
    W_xh = Mrnn.W_xh      # 0-dim tensor
    W_hh = Mrnn.W_hh      # 0-dim tensor

    # precompute powers of W_hh
    hh_pows = [W_hh**k for k in range(m)]

    # (5) compute gradients of W_xh and W_hh
    dW_xh = torch.zeros_like(W_xh)
    dW_hh = torch.zeros_like(W_hh)
    for i in range(m):
        for j in range(i+1):
            # ∂R[i,j]/∂W_xh = W_hh^(i-j)
            coeff = hh_pows[i-j]
            dW_xh = dW_xh + grad_R[i, j] * coeff
            # if i-j>0, ∂R[i,j]/∂W_hh = (i-j)*W_xh*W_hh^(i-j-1)
            if i-j > 0:
                dW_hh = dW_hh + grad_R[i, j] * W_xh * ((i-j) * W_hh**(i-j-1))

    # (6) Adam update for W_xh, W_hh, and b
    adam_t += 1

    # bias b (elementwise Adam)
    m_b  = beta1*m_b  + (1-beta1)*grad_b
    v_b  = beta2*v_b  + (1-beta2)*(grad_b*grad_b)
    m_hat_b = m_b / (1 - beta1**adam_t)
    v_hat_b = v_b / (1 - beta2**adam_t)
    step_b  = lr * m_hat_b / (torch.sqrt(v_hat_b) + eps)
    b.data -= step_b

    # W_xh
    m_xh = beta1*m_xh + (1-beta1)*dW_xh
    v_xh = beta2*v_xh + (1-beta2)*(dW_xh*dW_xh)
    m_hat = m_xh / (1 - beta1**adam_t)
    v_hat = v_xh / (1 - beta2**adam_t)
    step  = lr * m_hat / (torch.sqrt(v_hat) + eps)
    Mrnn.W_xh.data -= step

    # W_hh
    m_hh = beta1*m_hh + (1-beta1)*dW_hh
    v_hh = beta2*v_hh + (1-beta2)*(dW_hh*dW_hh)
    m_hat = m_hh / (1 - beta1**adam_t)
    v_hat = v_hh / (1 - beta2**adam_t)
    step  = lr * m_hat / (torch.sqrt(v_hat) + eps)
    Mrnn.W_hh.data -= step

    # (7) rebuild R with updated scalars
    Mrnn.rebuild()

if __name__ == "__main__":
    # 简单复制测试
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, n = 5, 5
    X = torch.tensor([[1,0,0,0,0],
                      [2,0,0,0,0],
                      [3,0,0,0,0],
                      [4,0,0,0,0],
                      [5,0,0,0,0]],
                     dtype=torch.float32, device=device)
    Y_true = X.clone()

    lr = 1e-2
    epochs = 200

    for ep in range(1, epochs+1):
        Y_pred, Z_lin = rnn_forward(X)
        loss = torch.mean((Y_pred - Y_true).pow(2)).item()
        if ep % 20 == 0:
            print(f"Epoch {ep:03d}, MSE Loss = {loss:.6f}")
        # MSE grad
        dY = 2 * (Y_pred - Y_true) / (m * n)
        rnn_backward(X, Z_lin, dY, lr)

    print("训练完成")
    print(f"最终 W_xh = {Mrnn.W_xh.item():.4f}, W_hh = {Mrnn.W_hh.item():.4f}")
    print("最终输出 Y_pred =")
    print(Y_pred)
