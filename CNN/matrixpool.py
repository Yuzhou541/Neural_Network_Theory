import torch
from Matrix.Matrix import Matrix

class matrixpool(Matrix):
    def __init__(self, m, n, p, device=torch.device("cuda" if torch.cuda.is_available() else "cpu")):
        L = m * n  
        num_rows = L // (p * p) 
        a = 1.0 / (p * p)
        mat = torch.zeros((num_rows, L), dtype=torch.float32, device=device)
        for i in range(num_rows):
            if i % 2 == 0:
                base = (i // 2) * (4 * p)
            else:
                base = (i // 2) * (4 * p) + 2
            for g in range(p):
                start_idx = base + g * (2 * p)
                for k in range(p):
                    idx = start_idx + k
                    if idx < L:
                        mat[i, idx] = a
        super().__init__(mat, device=device)
        self.m, self.n, self.p = m, n, p

    def __repr__(self):
        return f"matrixpool({self.data})"

    def backward(self, X_data, grad_Y, lr):
        grad_X = self.data.t().matmul(grad_Y)
        return grad_X

    

'''
m=n=4,p=2,a=1/(p*p)=0.25
[a,a,0,0,a,a,0,0,0,0,0,0,0,0,0,0]
[0,0,a,a,0,0,a,a,0,0,0,0,0,0,0,0]
[0,0,0,0,0,0,0,0,a,a,0,0,a,a,0,0]
[0,0,0,0,0,0,0,0,0,0,a,a,0,0,a,a]

'''
