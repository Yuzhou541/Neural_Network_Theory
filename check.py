
import math
import torch
from Matrix.Matrix import Matrix as mm
from RNN.matrixrnn import matrixrnn

if __name__ == "__main__":
    # 简单测试
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = 10
    Mrnn = matrixrnn(m, init_W_xh=2.0, init_W_hh=0.5, device=device)
    print("初始大矩阵:")
    print(Mrnn.data)

    # 修改标量，并 rebuild
    with torch.no_grad():
        Mrnn.W_xh.fill_(1.0)
        Mrnn.W_hh.fill_(1.0)
    Mrnn.rebuild()
    print("\n修改 W_xh=1, W_hh=1 后的大矩阵:")
    print(Mrnn.data)