# main1.py

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from Matrix.Matrix import Matrix as mm
import matplotlib.pyplot as plt

# 导入 conv→ReLU→pool→ReLU 模块
import conv_pool

# -------------------------------------------------------------------
# 1) 只用 conv_pool + 最后一层线性分类
# -------------------------------------------------------------------
class Model1:
    def __init__(self, m, n, p, num_classes, device=None):
        self.device = device or torch.device("cpu")
        self.p = p
        self.a = 1.0
        # 分类层参数延迟初始化
        self.W_cls = None
        self.b_cls = None
        self.C = num_classes

    def forward(self, X:mm):
        # conv_pool 的前向
        y1 = conv_pool.one_forward(X, p=self.p)  # Matrix (rows2,1)

        # 延迟初始化分类层
        if self.W_cls is None:
            rows2 = y1.shape[0]
            self.W_cls = mm(
                torch.randn(self.C, rows2, device=self.device)*0.01,
                device=self.device
            )
            self.b_cls = mm(
                torch.zeros(self.C, 1, device=self.device),
                device=self.device
            )

        logits = self.W_cls.matmul(y1) + self.b_cls  # (C,1)
        return logits, (y1,)

    def backward(self, cache, label, lr):
        y1, = cache
        # 重算 logits
        logits = self.W_cls.matmul(y1) + self.b_cls
        z = logits.data.flatten()
        # CrossEntropy
        loss = torch.nn.CrossEntropyLoss()(
            z.unsqueeze(0),
            torch.tensor([label], device=self.device)
        )
        # dL/dz
        prob = torch.nn.functional.softmax(z, dim=0)
        one_hot = torch.zeros_like(prob)
        one_hot[label] = 1.0
        dz = (prob - one_hot).view(-1,1)

        # grad 分类层
        gradW = mm(dz.matmul(y1.data.t()), device=self.device)
        gradb = mm(dz, device=self.device)
        self.W_cls.data -= lr * gradW.data
        self.b_cls.data -= lr * gradb.data

        # 传回到 y1
        dY1 = mm(self.W_cls.data.t().matmul(dz), device=self.device)
        # conv_pool 的反向
        conv_pool.one_backward(dY1, lr)

        return loss.item()

def train_and_eval():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, n, p, C = 28, 28, 2, 10

    model = Model1(m, n, p, C, device=device)

    tf = transforms.ToTensor()
    full_train = datasets.MNIST('./data', train=True,  download=True, transform=tf)
    full_test  = datasets.MNIST('./data', train=False, download=True, transform=tf)

    # 子集，6:1 比例
    SUB_TRAIN = 60000
    SUB_TEST  = int(SUB_TRAIN * len(full_test) / len(full_train))
    train_ds = Subset(full_train, list(range(SUB_TRAIN)))
    test_ds  = Subset(full_test,  list(range(SUB_TEST)))

    loader_tr = DataLoader(train_ds, batch_size=1, shuffle=True)
    loader_te = DataLoader(test_ds,  batch_size=1, shuffle=False)

    # 超参
    lr0 = 1e-3
    lr = lr0
    epochs = 150
    lr_decay_factor = 0.9
    lr_decay_epoch  = 4
    early_stop_patience = 10

    best_acc = 0.0
    no_improve = 0

    train_losses = []
    val_accs     = []

    for ep in range(1, epochs+1):
        total_loss = 0.0
        for idx, (img, lbl) in enumerate(loader_tr, start=1):
            X = mm(img.squeeze(0).squeeze(0).to(device), device=device)
            logits, cache = model.forward(X)
            loss = model.backward(cache, lbl.item(), lr)
            total_loss += loss
            if idx % 200 == 0:
                print(f"[1 ] Epoch {ep}, proc {idx}/{SUB_TRAIN}, loss={loss:.4f}")

        avg_train = total_loss / SUB_TRAIN
        train_losses.append(avg_train)

        # 验证
        correct = 0
        with torch.no_grad():
            for img, lbl in loader_te:
                X = mm(img.squeeze(0).squeeze(0).to(device), device=device)
                out, _ = model.forward(X)
                if torch.argmax(out.data) == lbl.item():
                    correct += 1
        acc = correct / SUB_TEST
        val_accs.append(acc)
        print(f"[1 ] → Epoch {ep:02d}: train_loss={avg_train:.4f}, val_acc={acc:.2%}, lr={lr:.1e}")

        # 早停
        if acc > best_acc + 1e-4:
            best_acc, no_improve = acc, 0
        else:
            no_improve += 1
            if no_improve >= early_stop_patience:
                print("[1 ] Early stopping")
                break

        # LR 衰减
        if ep % lr_decay_epoch == 0:
            lr *= lr_decay_factor
            print(f"[1 ] lr decayed → {lr:.1e}")

    # 绘图
    plt.figure(figsize=(6,3))
    plt.subplot(1,2,1)
    plt.plot(train_losses, marker='o'); plt.title("Train Loss")
    plt.subplot(1,2,2)
    plt.plot(val_accs,  marker='o'); plt.title("Val Acc")
    plt.tight_layout()
    plt.show()

    # 保存所有可训练参数，包括 conv_pool 和 分类层
    sd = {
        # conv_pool 参数
        'Wcnn':  conv_pool.Wcnn.data,
        'Wpool': conv_pool.Wpool.data,
        'b1':    conv_pool.b1.data,
        'b2':    conv_pool.b2.data,
        # Model1 分类层参数
        'a':     model.a,
        'W_cls': model.W_cls.data,
        'b_cls': model.b_cls.data,
    }
    torch.save(sd, "model1.pth")
    print("[1 ] Saved model1.pth")

def test_and_load():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 恢复 conv_pool 全局参数
    sd = torch.load("model1.pth", map_location=device)
    import conv_pool
    conv_pool.Wcnn  = mm(sd['Wcnn'],  device=device)
    conv_pool.Wpool = mm(sd['Wpool'], device=device)
    conv_pool.b1    = mm(sd['b1'],    device=device)
    conv_pool.b2    = mm(sd['b2'],    device=device)

    # 恢复分类层
    m, n, p, C = 28, 28, 2, 10
    model = Model1(m, n, p, C, device=device)
    model.a     = sd['a']
    model.W_cls = mm(sd['W_cls'], device=device)
    model.b_cls = mm(sd['b_cls'], device=device)

    # 测试单样本
    tf = transforms.ToTensor()
    ds = datasets.MNIST('./data', train=False, download=True, transform=tf)
    img, lbl = ds[0]
    X = mm(img.to(device).squeeze(0), device=device)
    out, _ = model.forward(X)
    print("True:", lbl, " Pred:", torch.argmax(out.data).item())

if __name__ == "__main__":
    train_and_eval()
    test_and_load()
