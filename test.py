# test_model.py

import torch
from main0 import CombinedModel
from Matrix.Matrix import Matrix as mm

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m,n,d = 5,5,5

    # 1) 实例化
    model = CombinedModel(m,n,d, device=device)

    # 2) 加载参数
    sd = torch.load("trained_model.pth", map_location=device)
    model.load_state_dict(sd)
    print("Model loaded.")

    # 3) 构造一个新的对角测试
    diag = torch.tensor([1,2,3,4,5], dtype=torch.float32, device=device)
    X = torch.diag(diag)
    X_mm = mm(X, device=device)

    # 4) 前向预测
    Y_pred, _ = model.forward(X_mm)

    print("Test X:\n", X)
    print("Expected 2*X:\n", 2*X)
    print("Predicted Y:\n", Y_pred.data)
    print("Combine weights a,b,c:", model.a, model.b, model.c)

if __name__=="__main__":
    main()
