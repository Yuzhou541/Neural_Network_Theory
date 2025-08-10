import torch
import math
import torch.nn.functional as F
from Matrix.Matrix import Matrix as mm
from CNN.matrixcnn import matrixcnn
from RNN.matrixrnn import matrixrnn

def tanh(x):
    return torch.tanh(x)

def dtanh(x):
    return 1 - torch.tanh(x)**2

def diag_matrix(M):
    diag_t = torch.diag(M.data.flatten())
    return mm(diag_t, device=M.device)

def slice_matrix(M, row_range, col_range):
    sliced_tensor = M.data[row_range[0]:row_range[1], col_range[0]:col_range[1]]
    return mm(sliced_tensor, device=M.device,
              activation=M.activation, activation_deriv=M.activation_deriv)

def update_matrix(M, grad, lr):
    mask = (M.data != 0).float()
    maskM = mm(mask, device=M.device)
    update_term = (grad * maskM) * lr
    M.data = M.data - update_term.data


Wcnn = None         
Wrnn = None         
W_reshape1 = None   
W_reshape2 = None  
b = None            
X_vec = None        
new_y1 = None       
new_y2 = None       
Z = None            
stored_m = None     
stored_n = None    

def one_forward(X):
    global Wcnn, Wrnn, W_reshape1, W_reshape2, b, X_vec, new_y1, new_y2, Z, stored_m, stored_n
    device = X.device
    stored_m, stored_n = X.shape
    X_vec = X.reshape(-1, 1)
    Wcnn = matrixcnn(stored_m, stored_n, r=2, stride=1, device=device)
    Wrnn  = matrixrnn(stored_m, stored_n, h=64, device=device)
    y1 = Wcnn.matmul(X_vec)   
    y2 = Wrnn.matmul(X_vec)     
    new_y1 = y1.reshape(-1, stored_n)
    new_y2 = y2.reshape(-1, stored_n)
    if W_reshape1 is None:
        W_reshape1 = mm(torch.randn(stored_m, new_y1.shape[0]) * 0.1, device=device)
    if W_reshape2 is None:
        W_reshape2 = mm(torch.randn(stored_m, new_y2.shape[0]) * 0.1, device=device)
    if b is None:
        b = mm(torch.zeros(stored_m, stored_n), device=device)
    Z = W_reshape1.matmul(new_y1) + W_reshape2.matmul(new_y2) + b
    Y_final = Z.activate(tanh)
    return Y_final

def one_backward(dY, lr):
    global Wcnn, Wrnn, W_reshape1, W_reshape2, b, X_vec, new_y1, new_y2, Z, stored_m, stored_n
    device = dY.device
    dY_vec = dY.reshape(-1, 1)
    deriv_mat = Z.activate(dtanh)
    deriv_col = deriv_mat.reshape(-1, 1)
    D = diag_matrix(deriv_col)
    dZ = D.matmul(dY_vec)
    dZ_mat = dZ.reshape(stored_m, stored_n)
    grad_W_reshape1 = dZ_mat.matmul(new_y1.transpose())
    grad_W_reshape2 = dZ_mat.matmul(new_y2.transpose())
    grad_b = dZ_mat
    update_matrix(W_reshape1, grad_W_reshape1, lr)
    update_matrix(W_reshape2, grad_W_reshape2, lr)
    update_matrix(b, grad_b, lr)
    d_new_y1 = W_reshape1.transpose().matmul(dZ_mat)  
    d_new_y2 = W_reshape2.transpose().matmul(dZ_mat)  
    d_new_y1_vec = d_new_y1.reshape(-1, 1)
    d_new_y2_vec = d_new_y2.reshape(-1, 1)
    grad_Wcnn = d_new_y1_vec.matmul(X_vec.transpose())
    grad_Wrnn = d_new_y2_vec.matmul(X_vec.transpose())
    update_matrix(Wcnn, grad_Wcnn, lr)
    update_matrix(Wrnn, grad_Wrnn, lr)
    return grad_W_reshape1, grad_W_reshape2, grad_Wcnn, grad_Wrnn

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = mm(torch.randn(5, 5), device=device)
    Y = one_forward(X)
    print("Forward output Y:")
    print(Y.data)
    dY = mm(torch.ones(Y.data.shape, dtype=torch.float32), device=device)
    lr = 0.01
    one_backward(dY, lr)
    Y_new = one_forward(X)
    print("Forward output Y after one backward update:")
    print(Y_new.data)
