import torch
import math
import torch.nn.functional as F
from Matrix.Matrix import Matrix as mm

# Global weights and intermediates
W31 = None   # Matrix, shape (d, d)
W32 = None   # Matrix, shape (d, d)
W33 = None   # Matrix, shape (n, d)
_d = None    # scalar d
Q = None     # Matrix, Xᵀ @ W31ᵀ, shape (n, d)
R = None     # Matrix, Q @ W32, shape (n, d)
M = None     # Matrix, R @ X, shape (n, n)
M_scaled = None  # Matrix, M / sqrt(d), shape (n, n)
soft = None      # Matrix, softmax rows of M_scaled, shape (n, n)
A = None         # Matrix, soft @ W33, shape (n, d)
Y = None         # Matrix, A @ X, shape (n, n)

def three_forward(X):
    global W31, W32, W33, _d, Q, R, M, M_scaled, soft, A, Y
    device = X.device
    d, n = X.shape
    if _d is None:
        _d = d

    if W31 is None:
        W31 = mm(torch.randn(d, d, device=device)*0.1, device=device)
    if W32 is None:
        W32 = mm(torch.randn(d, d, device=device)*0.1, device=device)
    if W33 is None:
        W33 = mm(torch.randn(n, d, device=device)*0.1, device=device)

    Q = X.transpose().matmul(W31.transpose())       
    R = Q.matmul(W32)                            
    M = R.matmul(X)                               
    scale = 1.0 / math.sqrt(_d)
    M_scaled = mm(M.data * scale, device=device)   

    soft = mm(F.softmax(M_scaled.data, dim=1), device=device) 

    A = soft.matmul(W33)                            

    Y = A.matmul(X)                                
    return Y

def three_backward(dY, lr):
    global W31, W32, W33, _d, Q, R, M, M_scaled, soft, A, Y
    device = dY.device
    d, n = None, None
    n1, n2 = dY.shape
    assert n1 == n2
    n = n1
    d = _d

    X = three_backward.last_X
    X_T = X.transpose()                            

    dA = dY.matmul(X_T)                           

    grad_W33 = soft.transpose().matmul(dA)         

    dsoft = dA.matmul(W33.transpose())            

    s = soft.data                                   
    ds = dsoft.data                                 
    row_dot = (ds * s).sum(dim=1, keepdim=True)     
    dscore = s * (ds - row_dot)                    

    scale = 1.0 / math.sqrt(d)
    grad_M = mm(dscore * scale, device=device)      

    grad_R = grad_M.matmul(X_T)                     

    grad_W32 = Q.transpose().matmul(grad_R)        

    dQ = grad_R.matmul(W32.transpose())            

    grad_W31 = X.matmul(dQ)                       

    W33.data -= lr * grad_W33.data
    mask31 = (W31.data != 0).float()
    W31.data -= lr * (grad_W31.data * mask31)
    mask32 = (W32.data != 0).float()
    W32.data -= lr * (grad_W32.data * mask32)

    return grad_W31, grad_W32, grad_W33

three_backward.last_X = None
_orig_three_forward = three_forward
def three_forward(X):
    three_backward.last_X = X
    return _orig_three_forward(X)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = mm(torch.randn(5,5, device=device), device=device)
    Y = three_forward(X)
    print("Forward Y:", Y.data.shape)
    dY = mm(torch.ones_like(Y.data), device=device)
    grads = three_backward(dY, lr=0.01)
    print("Gradient shapes:", [g.shape for g in grads])
    Y2 = three_forward(X)
    print("After update Y:", Y2.data)
