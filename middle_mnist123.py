# main_mnist.py

import os
# 允许重复加载 OpenMP 运行时，避免 libiomp5md.dll 重复初始化错误
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torch.utils.data import DataLoader, Subset                                     # <<< 修改（子集）
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from Matrix.Matrix import Matrix as mm
from one_block   import OneBlock
from two_block   import TwoBlock
from three_block import ThreeBlock
import matplotlib.pyplot as plt

# -------------------------------------------------------------------
# 1) 定义融合 + 分类模型 （保持不变）
# -------------------------------------------------------------------
class CombinedMNIST:
    def __init__(self, m, n, d, num_classes, device=None):
        self.device = device or torch.device("cpu")
        self.one   = OneBlock(m, n,    device=self.device)
        self.two   = TwoBlock(d,       device=self.device)
        self.three = ThreeBlock(d,     device=self.device)
        # 融合系数
        self.a = 1.0
        self.b = 1.0
        self.c = 1.0
        # 最后一层线性分类器
        self.W_cls = mm(
            torch.randn(num_classes, m*n, device=self.device)*0.01,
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
            self.a*y1.data + self.b*y2.data + self.c*y3.data,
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
        z = logits.data.flatten()
        ce = torch.nn.CrossEntropyLoss()
        loss = ce(z.unsqueeze(0), torch.tensor([label], device=self.device))
        prob = torch.nn.functional.softmax(z, dim=0)
        one_hot = torch.zeros_like(prob); one_hot[label] = 1.0
        dz = (prob - one_hot).reshape(-1,1)
        # 更新分类层
        vec = cache['vec']
        grad_W = mm(dz @ vec.data.t(), device=self.device)
        grad_b = mm(dz, device=self.device)
        self.W_cls.data -= lr * grad_W.data
        self.b_cls.data -= lr * grad_b.data
        # 反传到融合向量
        back_comb = mm(self.W_cls.data.t() @ dz, device=self.device)
        bcm = mm(back_comb.data.reshape(cache['combined'].data.shape),
                 device=self.device)
        da = (bcm.data * cache['y1'].data).sum().item()
        db = (bcm.data * cache['y2'].data).sum().item()
        dc = (bcm.data * cache['y3'].data).sum().item()
        self.a -= lr*da;  self.b -= lr*db;  self.c -= lr*dc
        gy1 = mm(self.a * bcm.data, device=self.device)
        gy2 = mm(self.b * bcm.data, device=self.device)
        gy3 = mm(self.c * bcm.data, device=self.device)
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
        def w(k): return mm(sd[k], device=self.device)
        self.one.Wcnn  = w('one_Wcnn')
        self.one.Wrnn  = w('one_Wrnn')
        self.one.Wr1   = w('one_Wr1')
        self.one.Wr2   = w('one_Wr2')
        self.one.b     = w('one_b')
        self.two.W21   = w('two_W21')
        self.two.W22   = w('two_W22')
        self.two.b21   = w('two_b21')
        self.two.b22   = w('two_b22')
        self.three.W31 = w('three_W31')
        self.three.W32 = w('three_W32')
        self.three.W33 = w('three_W33')
        self.three.b31 = w('three_b31')
        self.three.b32 = w('three_b32')
        self.three.b33 = w('three_b33')
        self.a = sd['a']; self.b = sd['b']; self.c = sd['c']
        self.W_cls = w('W_cls')
        self.b_cls = w('b_cls')


# -------------------------------------------------------------------
# 2) 训练／验证、早停、LR 衰减、子集采样、绘制曲线
# -------------------------------------------------------------------
def train_mnist():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, n, d, C = 28, 28, 28, 10

    model = CombinedMNIST(m, n, d, C, device=device)

    tf = transforms.Compose([transforms.ToTensor()])
    full_train = datasets.MNIST('./data', train=True,  download=True, transform=tf)
    full_test  = datasets.MNIST('./data', train=False, download=True, transform=tf)

    # <<< 修改（子集）：截取子集同时保持 6:1 比例
    SUB_TRAIN = 6000
    SUB_TEST  = int(SUB_TRAIN * len(full_test) / len(full_train))
    train_ds = Subset(full_train, list(range(SUB_TRAIN)))
    test_ds  = Subset(full_test,  list(range(SUB_TEST)))

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=1, shuffle=False)

    # 超参
    lr0 = 1e-3
    lr = lr0
    epochs = 7                                    # 100–150 epoch
    lr_decay_factor = 0.9
    lr_decay_epoch  = 4
    early_stop_patience = 3

    best_acc = 0.0
    no_improve = 0

    train_losses = []
    val_accs     = []

    N_train = SUB_TRAIN                              # <<< 修改（子集）
    N_test  = SUB_TEST

    for ep in range(1, epochs+1):
        total_loss = 0.0
        for idx, (img, lbl) in enumerate(train_loader, start=1):
            X = mm(img.to(device).squeeze(0).squeeze(0), device=device)
            logits, cache = model.forward(X)
            loss = model.backward(cache, lbl.item(), lr)
            total_loss += loss
            if idx % 200 == 0:
                print(f" Epoch {ep}, proc {idx}/{N_train}, loss={loss:.4f}")

        avg_train = total_loss / N_train
        train_losses.append(avg_train)

        # 验证
        correct = 0
        with torch.no_grad():
            for img_t, lbl_t in test_loader:
                Xt = mm(img_t.to(device).squeeze(0).squeeze(0), device=device)
                out, _ = model.forward(Xt)
                if torch.argmax(out.data) == lbl_t.item():
                    correct += 1
        acc = correct / N_test
        val_accs.append(acc)
        print(f" → Epoch {ep:03d}: train_loss={avg_train:.4f}, val_acc={acc:.2%}, lr={lr:.4e}")

        # 早停
        if acc > best_acc + 1e-4:
            best_acc = acc
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= early_stop_patience:
                print(f"Early stopping at epoch {ep} (best val_acc={best_acc:.2%})")
                break

        # LR 衰减
        if ep % lr_decay_epoch == 0:
            lr *= lr_decay_factor
            print(f"  lr decayed to {lr:.4e}")

    # 绘制曲线
    plt.figure(figsize=(8,4))
    plt.subplot(1,2,1)
    plt.plot(range(1,len(train_losses)+1), train_losses, marker='o')
    plt.xlabel('Epoch'); plt.ylabel('Train MSE Loss'); plt.title('Train Loss'); plt.grid(True)

    plt.subplot(1,2,2)
    plt.plot(range(1,len(val_accs)+1), val_accs, marker='o', color='orange')
    plt.xlabel('Epoch'); plt.ylabel('Validation Accuracy'); plt.title('Val Acc'); plt.grid(True)

    plt.tight_layout()
    plt.show()

    torch.save(model.state_dict(), "mnist_model.pth")
    print("模型已保存至 mnist_model.pth")


# -------------------------------------------------------------------
# 3) 单样本测试
# -------------------------------------------------------------------
def test_mnist():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, n, d, C = 28, 28, 28, 10
    model = CombinedMNIST(m, n, d, C, device=device)

    sd = torch.load("mnist_model.pth", map_location=device)
    model.load_state_dict(sd)

    tf = transforms.Compose([transforms.ToTensor()])
    test_ds = datasets.MNIST('./data', train=False, download=True, transform=tf)
    img, lbl = test_ds[0]
    X = mm(img.to(device).squeeze(0), device=device)
    out, _ = model.forward(X)
    print("True:", lbl, " Pred:", torch.argmax(out.data).item())


if __name__ == "__main__":
    train_mnist()
    test_mnist()
