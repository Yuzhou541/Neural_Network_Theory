# one_block.py
import torch
from Matrix.Matrix import Matrix as mm
from CNN.matrixcnn import matrixcnn
from RNN.matrixrnn import matrixrnn

def tanh(x): return torch.tanh(x)
def dtanh(x): return 1 - torch.tanh(x)**2

def diag_matrix(M):
    diag_t = torch.diag(M.data.flatten())
    return mm(diag_t, device=M.device)

def update_matrix(M, grad, lr):
    mask = (M.data != 0).float()
    M.data = M.data - lr * (grad.data * mask)

class OneBlock:
    """Conv+RNN 展平 + 双重重塑 + tanh"""
    def __init__(self, m, n, r=2, h=64, device=None):
        self.m, self.n = m, n
        self.device = device or torch.device("cpu")
        self.Wcnn = None
        self.Wrnn = None
        self.Wr1  = None
        self.Wr2  = None
        self.b    = None
        # cache
        self.X_vec = None
        self.new_y1 = None
        self.new_y2 = None
        self.Z = None

    def forward(self, X:mm):
        device = X.device
        self.stored_m, self.stored_n = X.shape
        # 展平
        self.X_vec = X.reshape(-1, 1)
        # 延迟初始化
        self.Wcnn = matrixcnn(self.stored_m, self.stored_n, r=2, stride=1, device=device)
        self.Wrnn = matrixrnn(self.stored_m, self.stored_n, h=64, device=device)
        # 投影
        y1 = self.Wcnn.matmul(self.X_vec)
        y2 = self.Wrnn.matmul(self.X_vec)
        # reshape
        self.new_y1 = y1.reshape(-1, self.stored_n)
        self.new_y2 = y2.reshape(-1, self.stored_n)
        # 延迟初始化 reshape 权重
        if self.Wr1 is None:
            self.Wr1 = mm(torch.randn(self.stored_m, self.new_y1.shape[0])*0.1, device=device)
            self.Wr2 = mm(torch.randn(self.stored_m, self.new_y2.shape[0])*0.1, device=device)
            self.b   = mm(torch.zeros(self.stored_m, self.stored_n), device=device)
        # 组合 + 激活
        self.Z = self.Wr1.matmul(self.new_y1) \
               + self.Wr2.matmul(self.new_y2) \
               + self.b
        return self.Z.activate(tanh)

    def backward(self, dY:mm, lr):
        # dY: (m,n)
        # (1) 展平
        dY_vec = dY.reshape(-1, 1)
        # (2) 激活导数
        deriv = self.Z.activate(dtanh).reshape(-1,1)
        D = diag_matrix(deriv)
        dZ = D.matmul(dY_vec)              # (m*n,1)
        dZ_mat = dZ.reshape(self.stored_m, self.stored_n)
        # (3) reshape 权重梯度
        grad_Wr1 = dZ_mat.matmul(self.new_y1.transpose())
        grad_Wr2 = dZ_mat.matmul(self.new_y2.transpose())
        grad_b   = dZ_mat
        update_matrix(self.Wr1, grad_Wr1, lr)
        update_matrix(self.Wr2, grad_Wr2, lr)
        update_matrix(self.b,   grad_b,   lr)
        # (4) 传回 new_y
        d_new_y1 = self.Wr1.transpose().matmul(dZ_mat)
        d_new_y2 = self.Wr2.transpose().matmul(dZ_mat)
        d_new_y1_vec = d_new_y1.reshape(-1,1)
        d_new_y2_vec = d_new_y2.reshape(-1,1)
        # (5) CNN/RNN 梯度
        grad_Wcnn = d_new_y1_vec.matmul(self.X_vec.transpose())
        grad_Wrnn = d_new_y2_vec.matmul(self.X_vec.transpose())
        update_matrix(self.Wcnn, grad_Wcnn, lr)
        update_matrix(self.Wrnn, grad_Wrnn, lr)
        # (6) 传回上一层梯度
        dX1 = self.Wcnn.transpose().matmul(d_new_y1_vec)
        dX2 = self.Wrnn.transpose().matmul(d_new_y2_vec)
        dX_vec = dX1 + dX2  # Matrix
        # **直接返回 Matrix 对象，无需再用 mm(...) 包装**
        return dX_vec.reshape(self.stored_m, self.stored_n)
