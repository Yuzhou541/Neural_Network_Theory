import torch
import math
from Matrix.Matrix import Matrix as mm

W2_1 = None  
W2_2 = None  
X_global = None  

def two_forward(X):
    global W2_1, W2_2, X_global
    X_global = X 
    d = X.shape[0]  
    X_T = X.transpose()
    temp = W2_1.transpose()
    Y = X_T @ temp @ W2_2 @ X
    scale = 1.0 / math.sqrt(d)
    Y = Y * scale
    return Y

def two_backward(dY, lr):
    global W2_1, W2_2, X_global
    d = W2_1.shape[0]
    scale = 1.0 / math.sqrt(d)
    g = dY.data.item()
    G = X_global.matmul(X_global.transpose())
    grad_W2_1 = G.matmul(W2_2.transpose()) * (g * scale)
    grad_W2_2 = W2_1.matmul(G) * (g * scale)
    W2_1.data = W2_1.data - lr * grad_W2_1.data
    W2_2.data = W2_2.data - lr * grad_W2_2.data
    return grad_W2_1, grad_W2_2

if __name__ == "__main__":
    torch.manual_seed(0)
    d = 5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    W2_1 = mm(torch.randn(d, d) * 0.1, device=device)
    W2_2 = mm(torch.randn(d, d) * 0.1, device=device)
    X = mm(torch.randn(d, 6), device=device)
    Y = two_forward(X)
    print("Forward output Y:")
    print(Y.data)
    dY = mm(torch.ones(1, 1, dtype=torch.float32), device=device)
    lr = 0.01
    two_backward(dY, lr)
    Y_new = two_forward(X)
    print("Forward output Y after backward update:")
    print(Y_new.data)
