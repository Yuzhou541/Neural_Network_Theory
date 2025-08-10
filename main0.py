# main.py

import torch
from Matrix.Matrix import Matrix as mm
from one_block   import OneBlock
from two_block   import TwoBlock
from three_block import ThreeBlock

class CombinedModel:
    def __init__(self, m, n, d, device=None):
        self.device = device or torch.device("cpu")
        # 三个并行子模块
        self.one   = OneBlock(m, n, device=self.device)
        self.two   = TwoBlock(d,    device=self.device)
        self.three = ThreeBlock(d,   device=self.device)
        # 可训练的加权系数
        self.a = 1.0
        self.b = 1.0
        self.c = 1.0

    def forward(self, x:mm):
        y1 = self.one.forward(x)        # (m,n)
        y2 = self.two.forward(x)        # (d,d) → 这里 d==m==n
        y3 = self.three.forward(x)      # (m,n)
        # 按 a,b,c 加权求和
        Y = mm(
            self.a * y1.data +
            self.b * y2.data +
            self.c * y3.data,
            device=self.device
        )
        return Y, (y1, y2, y3)

    def backward(self, dY:mm, lr, cache):
        y1, y2, y3 = cache
        # 保存旧的 a,b,c
        a0, b0, c0 = self.a, self.b, self.c
        # 计算标量梯度
        da = (dY.data * y1.data).sum().item()
        db = (dY.data * y2.data).sum().item()
        dc = (dY.data * y3.data).sum().item()
        # 更新 a,b,c
        self.a -= lr * da
        self.b -= lr * db
        self.c -= lr * dc

        # 分配给每个子模块的梯度
        dY1 = mm(a0 * dY.data, device=self.device)
        dY2 = mm(b0 * dY.data, device=self.device)
        dY3 = mm(c0 * dY.data, device=self.device)

        # 依次反向
        _ = self.one.backward(dY1,    lr)
        _ = self.two.backward(dY2,    lr)
        _ = self.three.backward(dY3,  lr)
        return da, db, dc

    def state_dict(self):
        """收集所有可训练参数"""
        return {
            # OneBlock
            'one_Wcnn':       self.one.Wcnn.data,
            'one_Wrnn':       self.one.Wrnn.data,
            'one_Wr1':        self.one.Wr1.data,
            'one_Wr2':        self.one.Wr2.data,
            'one_b':          self.one.b.data,
            # TwoBlock
            'two_W21':        self.two.W21.data,
            'two_W22':        self.two.W22.data,
            'two_b21':        self.two.b21.data,
            'two_b22':        self.two.b22.data,
            # ThreeBlock
            'three_W31':      self.three.W31.data,
            'three_W32':      self.three.W32.data,
            'three_W33':      self.three.W33.data,
            'three_b31':      self.three.b31.data,
            'three_b32':      self.three.b32.data,
            'three_b33':      self.three.b33.data,
            # Combine scalars
            'a': self.a,
            'b': self.b,
            'c': self.c,
        }

    def load_state_dict(self, sd):
        """从字典恢复参数"""
        # OneBlock
        self.one.Wcnn        = mm(sd['one_Wcnn'],       device=self.device)
        self.one.Wrnn        = mm(sd['one_Wrnn'],       device=self.device)
        self.one.W_reshape1  = mm(sd['one_Wr1'],  device=self.device)
        self.one.W_reshape2  = mm(sd['one_Wr2'],  device=self.device)
        self.one.b           = mm(sd['one_b'],          device=self.device)
        # TwoBlock
        self.two.W21         = mm(sd['two_W21'],        device=self.device)
        self.two.W22         = mm(sd['two_W22'],        device=self.device)
        self.two.b21         = mm(sd['two_b21'],        device=self.device)
        self.two.b22         = mm(sd['two_b22'],        device=self.device)
        # ThreeBlock
        self.three.W31       = mm(sd['three_W31'],      device=self.device)
        self.three.W32       = mm(sd['three_W32'],      device=self.device)
        self.three.W33       = mm(sd['three_W33'],      device=self.device)
        self.three.b31       = mm(sd['three_b31'],      device=self.device)
        self.three.b32       = mm(sd['three_b32'],      device=self.device)
        self.three.b33       = mm(sd['three_b33'],      device=self.device)
        # Combine scalars
        self.a = sd['a']
        self.b = sd['b']
        self.c = sd['c']

def generate_dataset(N, m, n, device):
    """生成 N 个 (X, 2X) 对角矩阵样本"""
    data = []
    for _ in range(N):
        diag = torch.rand(min(m,n), device=device)
        X = torch.diag(diag)
        Y = 2.0 * X
        data.append((mm(X, device=device), mm(Y, device=device)))
    return data

def train(model, dataset, lr, epochs):
    for epoch in range(1, epochs+1):
        total_loss = 0.0
        for X, T in dataset:
            Y_pred, cache = model.forward(X)
            diff = Y_pred.data - T.data
            loss = (diff*diff).mean().item()
            total_loss += loss
            dY = mm((2*diff/diff.numel()), device=X.device)
            model.backward(dY, lr, cache)
        avg = total_loss / len(dataset)
        if epoch == 1 or epoch % 50 == 0:
            print(f"Epoch {epoch:04d}  avg MSE={avg:.6f}")

if __name__ == "__main__":
    # 设备与维度
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, n, d = 5, 5, 5

    # 实例化
    model = CombinedModel(m, n, d, device=device)

    # 生成 1000 样本
    dataset = generate_dataset(1000, m, n, device)

    # 训练
    lr = 1e-3
    epochs = 50
    train(model, dataset, lr, epochs)

    # 保存
    torch.save(model.state_dict(), "trained_model.pth")
    print("模型已保存到 trained_model.pth")

    # 加载演示
    new_model = CombinedModel(m, n, d, device=device)
    sd = torch.load("trained_model.pth", map_location=device)
    new_model.load_state_dict(sd)
    print("已加载到 new_model")

    # 测试
    test_diag = torch.tensor([1,2,3,4,5], dtype=torch.float32, device=device)
    X_test = mm(torch.diag(test_diag), device=device)
    Y_expect = 2.0 * X_test.data
    Y_pred, _ = new_model.forward(X_test)

    print("\nTest X:")
    print(X_test.data)
    print("Expected 2·X:")
    print(Y_expect)
    print("Predicted Y:")
    print(Y_pred.data)
    print("Learned a,b,c:", new_model.a, new_model.b, new_model.c)
