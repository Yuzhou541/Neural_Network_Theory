# main_mnist.py

import os
# 允许重复加载 OpenMP 运行时，避免 libiomp5md.dll 重复初始化错误
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from Matrix.Matrix import Matrix as mm
from one_block   import OneBlock
from two_block   import TwoBlock
from three_block import ThreeBlock

import matplotlib.pyplot as plt  # <<< 修改：引入绘图

# -------------------------------------------------------------------
# 1) 定义融合 + 分类模型 （保持不变）
# -------------------------------------------------------------------
class CombinedMNIST:
    def __init__(self, m, n, d, num_classes, device=None):
        self.device = device or torch.device("cpu")
        self.one   = OneBlock(m, n, device=self.device)
        self.two   = TwoBlock(d,    device=self.device)
        self.three = ThreeBlock(d,   device=self.device)
        self.a = 1.0
        self.b = 1.0
        self.c = 1.0
        self.W_cls = mm(
            torch.randn(num_classes, m*n, device=self.device) * 0.01,
            device=self.device
        )
        self.b_cls = mm(
            torch.zeros(num_classes, 1, device=self.device),
            device=self.device
        )

    def forward(self, X:mm):
        y1 = self.one.forward(X)
        y2 = self.two.forward(X)
        y3 = self.three.forward(X)
        combined = mm(
            self.a * y1.data + self.b * y2.data + self.c * y3.data,
            device=self.device
        )
        vec = mm(combined.data.reshape(-1,1), device=self.device)
        logits = self.W_cls.matmul(vec) + self.b_cls
        cache = {
            'y1': y1, 'y2': y2, 'y3': y3,
            'combined': combined, 'vec': vec,
            'logits': logits
        }
        return logits, cache

    def backward(self, cache, label:int, lr:float):
        logits = cache['logits']
        logit_tensor = logits.data.flatten()
        ce = torch.nn.CrossEntropyLoss()
        loss = ce(logit_tensor.unsqueeze(0),
                  torch.tensor([label], device=self.device))

        # dL/dlogits
        prob = torch.nn.functional.softmax(logit_tensor, dim=0)
        one_hot = torch.zeros_like(prob); one_hot[label] = 1.0
        dlogits = (prob - one_hot).reshape(-1,1)

        # 更新分类层
        vec = cache['vec']
        grad_Wcls = mm(dlogits @ vec.data.transpose(0,1),
                       device=self.device)
        grad_bcls = mm(dlogits, device=self.device)
        self.W_cls.data -= lr * grad_Wcls.data
        self.b_cls.data -= lr * grad_bcls.data

        # 反向到 combined
        back_comb = mm(self.W_cls.data.transpose(0,1) @ dlogits,
                       device=self.device)
        back_comb_mat = mm(
            back_comb.data.reshape(cache['combined'].data.shape),
            device=self.device
        )

        da = (back_comb_mat.data * cache['y1'].data).sum().item()
        db = (back_comb_mat.data * cache['y2'].data).sum().item()
        dc = (back_comb_mat.data * cache['y3'].data).sum().item()
        self.a -= lr * da
        self.b -= lr * db
        self.c -= lr * dc

        gy1 = mm(self.a * back_comb_mat.data, device=self.device)
        gy2 = mm(self.b * back_comb_mat.data, device=self.device)
        gy3 = mm(self.c * back_comb_mat.data, device=self.device)
        _ = self.one.backward(gy1, lr)
        _ = self.two.backward(gy2, lr)
        _ = self.three.backward(gy3, lr)

        return loss.item()

    def state_dict(self):
        return {
            'one_Wcnn':   self.one.Wcnn.data,
            'one_Wrnn':   self.one.Wrnn.data,
            'one_Wr1':    self.one.Wr1.data,
            'one_Wr2':    self.one.Wr2.data,
            'one_b':      self.one.b.data,
            'two_W21':    self.two.W21.data,
            'two_W22':    self.two.W22.data,
            'two_b21':    self.two.b21.data,
            'two_b22':    self.two.b22.data,
            'three_W31':  self.three.W31.data,
            'three_W32':  self.three.W32.data,
            'three_W33':  self.three.W33.data,
            'three_b31':  self.three.b31.data,
            'three_b32':  self.three.b32.data,
            'three_b33':  self.three.b33.data,
            'a': self.a, 'b': self.b, 'c': self.c,
            'W_cls': self.W_cls.data,
            'b_cls': self.b_cls.data,
        }

    def load_state_dict(self, sd):
        def w(key): return mm(sd[key], device=self.device)
        self.one.Wcnn       = w('one_Wcnn')
        self.one.Wrnn       = w('one_Wrnn')
        self.one.Wr1        = w('one_Wr1')
        self.one.Wr2        = w('one_Wr2')
        self.one.b          = w('one_b')
        self.two.W21        = w('two_W21')
        self.two.W22        = w('two_W22')
        self.two.b21        = w('two_b21')
        self.two.b22        = w('two_b22')
        self.three.W31      = w('three_W31')
        self.three.W32      = w('three_W32')
        self.three.W33      = w('three_W33')
        self.three.b31      = w('three_b31')
        self.three.b32      = w('three_b32')
        self.three.b33      = w('three_b33')
        self.a = sd['a']; self.b = sd['b']; self.c = sd['c']
        self.W_cls = w('W_cls')
        self.b_cls = w('b_cls')

# -------------------------------------------------------------------
# 2) 加载 MNIST，截取子集，训练、评估、保存，绘制 loss 曲线
# -------------------------------------------------------------------
def train_mnist():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, n, d = 28, 28, 28
    num_classes = 10

    print("start training, device:", device)
    model = CombinedMNIST(m, n, d, num_classes, device=device)

    transform = transforms.Compose([transforms.ToTensor()])
    full_train = datasets.MNIST(root='./data', train=True,
                               download=True, transform=transform)
    full_test  = datasets.MNIST(root='./data', train=False,
                               download=True, transform=transform)

    # 截取子集，同时保持 6:1 比例
    SUB_TRAIN = 1000
    SUB_TEST  = int(SUB_TRAIN * len(full_test) / len(full_train))
    train_ds = Subset(full_train, list(range(SUB_TRAIN)))
    test_ds  = Subset(full_test,  list(range(SUB_TEST)))

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=1, shuffle=False)

    lr = 1e-3
    epochs = 3  # 演示用

    train_losses = []  # <<< 修改：记录每个 epoch 的平均训练损失

    for ep in range(1, epochs+1):
        total_loss = 0.0
        for idx, (img, label) in enumerate(train_loader, start=1):
            img = img.to(device).squeeze(0).squeeze(0)
            X = mm(img, device=device)
            logits, cache = model.forward(X)
            loss = model.backward(cache, label.item(), lr)
            total_loss += loss
            if idx % 200 == 0:
                print(f"  Epoch {ep}, proc {idx}/{SUB_TRAIN}, loss={loss:.4f}")

        avg_train = total_loss / SUB_TRAIN
        train_losses.append(avg_train)  # <<< 修改：追加到列表

        # 子集上评估
        correct = 0
        with torch.no_grad():
            for img_tst, lbl_tst in test_loader:
                img_tst = img_tst.to(device).squeeze(0).squeeze(0)
                X_tst = mm(img_tst, device=device)
                logits_tst, _ = model.forward(X_tst)
                pred = torch.argmax(logits_tst.data.flatten()).item()
                if pred == lbl_tst.item():
                    correct += 1
        acc = correct / SUB_TEST
        print(f"Epoch {ep} → train loss={avg_train:.6f}, test acc={acc:.2%}")

    # <<< 修改：训练结束后绘制训练 loss 曲线
    plt.figure()
    plt.plot(range(1, epochs+1), train_losses, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Average Training Loss')
    plt.title('Training Loss Curve')
    plt.grid(True)
    plt.show()

    torch.save(model.state_dict(), "mnist_model.pth")
    print("模型已保存在 mnist_model.pth")

# -------------------------------------------------------------------
# 3) 单张样本测试
# -------------------------------------------------------------------
def test_mnist():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, n, d = 28, 28, 28
    num_classes = 10

    model = CombinedMNIST(m, n, d, num_classes, device=device)
    sd = torch.load("mnist_model.pth", map_location=device)
    model.load_state_dict(sd)

    transform = transforms.Compose([transforms.ToTensor()])
    test_ds = datasets.MNIST(root='./data', train=False,
                             download=True, transform=transform)
    img, label = test_ds[0]
    X = mm(img.to(device).squeeze(0), device=device)
    logits, _ = model.forward(X)
    pred = torch.argmax(logits.data.flatten()).item()
    print("True label:", label, " Predicted:", pred)

if __name__ == "__main__":
    train_mnist()
    test_mnist()
