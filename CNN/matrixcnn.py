from Matrix.Matrix import Matrix
import torch

class matrixcnn(Matrix):
    def __init__(self, m, n, r, stride=1, device=torch.device("cuda" if torch.cuda.is_available() else "cpu")):
        L = m * n  
        N0 = []
        for i in range(r):
            start = i * n
            for j in range(r):
                N0.append(start + j)
        N0.sort()  
        max_N0 = max(N0)  
        total_rows = ((L - max_N0) // stride) + 1
        rows = []
        for i in range(total_rows):
            row = torch.zeros(L, dtype=torch.float32, device=device)
            shift = i * stride  
            for x in N0:
                pos = x + shift
                if pos < L:
                    row[pos] = torch.rand(1, dtype=torch.float32, device=device)
            rows.append(row.unsqueeze(0))
        matrix_data = torch.cat(rows, dim=0)
        super().__init__(matrix_data, device=device)
    
    def __repr__(self):
        return f"matrixcnn({self.data})"



'''
m=5,n=5,r=2
[a,b,0,0,0,c,d,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
[0,a,b,0,0,0,c,d,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
[0,0,a,b,0,0,0,c,d,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
[0,0,0,a,b,0,0,0,c,d,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
[0,0,0,0,a,b,0,0,0,c,d,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
[0,0,0,0,0,a,b,0,0,0,c,d,0,0,0,0,0,0,0,0,0,0,0,0,0]
[0,0,0,0,0,0,a,b,0,0,0,c,d,0,0,0,0,0,0,0,0,0,0,0,0]
[0,0,0,0,0,0,0,a,b,0,0,0,c,d,0,0,0,0,0,0,0,0,0,0,0]
[0,0,0,0,0,0,0,0,a,b,0,0,0,c,d,0,0,0,0,0,0,0,0,0,0]
[0,0,0,0,0,0,0,0,0,a,b,0,0,0,c,d,0,0,0,0,0,0,0,0,0]
[0,0,0,0,0,0,0,0,0,0,a,b,0,0,0,c,d,0,0,0,0,0,0,0,0]
[0,0,0,0,0,0,0,0,0,0,0,a,b,0,0,0,c,d,0,0,0,0,0,0,0]
[0,0,0,0,0,0,0,0,0,0,0,0,a,b,0,0,0,c,d,0,0,0,0,0,0]
[0,0,0,0,0,0,0,0,0,0,0,0,0,a,b,0,0,0,c,d,0,0,0,0,0]
[0,0,0,0,0,0,0,0,0,0,0,0,0,0,a,b,0,0,0,c,d,0,0,0,0]
[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,a,b,0,0,0,c,d,0,0,0]
[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,a,b,0,0,0,c,d,0,0]
[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,a,b,0,0,0,c,d,0]
[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,a,b,0,0,0,c,d]
every row a,b,c,d is different random number

'''