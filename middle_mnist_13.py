# main13.py

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from Matrix.Matrix import Matrix as mm
from one_block     import OneBlock
from three_block   import ThreeBlock
import matplotlib.pyplot as plt

class Model13:
    """只用 OneBlock 与 ThreeBlock 的融合 + 分类"""
    def __init__(self, m, n, d, num_classes, device=None):
        self.device = device or torch.device("cpu")
        self.one   = OneBlock(m, n,    device=self.device)
        self.three = ThreeBlock(d,     device=self.device)
        self.a = 1.0
        self.c = 1.0
        self.W_cls = mm(torch.randn(num_classes, m*n, device=self.device)*0.01,
                        device=self.device)
        self.b_cls = mm(torch.zeros(num_classes, 1, device=self.device),
                        device=self.device)

    def forward(self, X:mm):
        y1 = self.one.forward(X)
        y3 = self.three.forward(X)
        combined = mm(self.a*y1.data + self.c*y3.data, device=self.device)
        vec = mm(combined.data.reshape(-1,1), device=self.device)
        logits = self.W_cls.matmul(vec) + self.b_cls
        cache = (y1, y3, combined, vec)
        return logits, cache

    def backward(self, cache, label, lr):
        y1, y3, combined, vec = cache
        logits = self.W_cls.matmul(vec) + self.b_cls
        z = logits.data.flatten()
        loss = torch.nn.CrossEntropyLoss()(z.unsqueeze(0),
                                           torch.tensor([label], device=self.device))
        prob = torch.nn.functional.softmax(z, dim=0)
        one_hot = torch.zeros_like(prob); one_hot[label]=1.0
        dz = (prob - one_hot).reshape(-1,1)
        # 更新分类器
        gradW = mm(dz @ vec.data.t(), device=self.device)
        gradb = mm(dz, device=self.device)
        self.W_cls.data -= lr * gradW.data
        self.b_cls.data -= lr * gradb.data
        # 反传
        back = mm(self.W_cls.data.t() @ dz, device=self.device)
        bcm  = mm(back.data.reshape(combined.data.shape), device=self.device)
        da = (bcm.data * y1.data).sum().item()
        dc = (bcm.data * y3.data).sum().item()
        self.a -= lr * da
        self.c -= lr * dc
        # 子模块
        g1 = mm(self.a * bcm.data, device=self.device)
        g3 = mm(self.c * bcm.data, device=self.device)
        _ = self.one.backward(g1, lr)
        _ = self.three.backward(g3, lr)
        return loss.item()

    def state_dict(self):
        return {
            'one_Wcnn':   self.one.Wcnn.data,
            'one_Wrnn':   self.one.Wrnn.data,
            'one_Wr1':    self.one.Wr1.data,
            'one_Wr2':    self.one.Wr2.data,
            'one_b':      self.one.b.data,
            'three_W31':  self.three.W31.data,
            'three_W32':  self.three.W32.data,
            'three_W33':  self.three.W33.data,
            'three_b31':  self.three.b31.data,
            'three_b32':  self.three.b32.data,
            'three_b33':  self.three.b33.data,
            'a':          self.a,
            'c':          self.c,
            'W_cls':      self.W_cls.data,
            'b_cls':      self.b_cls.data,
        }

    def load_state_dict(self, sd):
        def w(k): return mm(sd[k], device=self.device)
        self.one.Wcnn       = w('one_Wcnn')
        self.one.Wrnn       = w('one_Wrnn')
        self.one.Wr1        = w('one_Wr1')
        self.one.Wr2        = w('one_Wr2')
        self.one.b          = w('one_b')
        self.three.W31      = w('three_W31')
        self.three.W32      = w('three_W32')
        self.three.W33      = w('three_W33')
        self.three.b31      = w('three_b31')
        self.three.b32      = w('three_b32')
        self.three.b33      = w('three_b33')
        self.a              = sd['a']
        self.c              = sd['c']
        self.W_cls          = w('W_cls')
        self.b_cls          = w('b_cls')

def train_and_eval():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, n, d, C = 28, 28, 28, 10
    model = Model13(m, n, d, C, device=device)

    tf = transforms.ToTensor()
    full_train = datasets.MNIST('./data', train=True,  download=True, transform=tf)
    full_test  = datasets.MNIST('./data', train=False, download=True, transform=tf)
    SUB_TRAIN = 6000
    SUB_TEST  = int(SUB_TRAIN * len(full_test) / len(full_train))
    loader_tr = DataLoader(Subset(full_train, list(range(SUB_TRAIN))), batch_size=1, shuffle=True)
    loader_te = DataLoader(Subset(full_test,  list(range(SUB_TEST))), batch_size=1, shuffle=False)

    # 超参
    lr0 = 1e-3
    lr = lr0
    epochs = 10
    lr_decay_factor = 0.9
    lr_decay_epoch  = 4
    early_stop_patience = 3

    best_acc = 0.0
    no_improve = 0

    train_losses = []
    val_accs     = []

    N_train = SUB_TRAIN
    N_test  = SUB_TEST

    for ep in range(1, epochs+1):
        total_loss = 0.0
        for idx, (img, lbl) in enumerate(loader_tr, start=1):
            X = mm(img.squeeze().to(device), device)
            logits, cache = model.forward(X)
            loss = model.backward(cache, lbl.item(), lr)
            total_loss += loss
            if idx % 200 == 0:
                print(f"[13] Epoch {ep}, proc {idx}/{N_train}, loss={loss:.4f}")

        avg_train = total_loss / N_train
        train_losses.append(avg_train)

        correct = 0
        with torch.no_grad():
            for img, lbl in loader_te:
                X = mm(img.squeeze().to(device), device)
                out, _ = model.forward(X)
                if torch.argmax(out.data) == lbl.item():
                    correct += 1
        acc = correct / N_test
        val_accs.append(acc)
        print(f"[13] → Epoch {ep:02d}: train_loss={avg_train:.4f}, val_acc={acc:.2%}, lr={lr:.1e}")

        if acc > best_acc + 1e-4:
            best_acc, no_improve = acc, 0
        else:
            no_improve += 1
            if no_improve >= early_stop_patience:
                print("[13] Early stopping")
                break

        if ep % lr_decay_epoch == 0:
            lr *= lr_decay_factor
            print(f"[13] lr decayed → {lr:.1e}")

    plt.figure(figsize=(6,3))
    plt.subplot(1,2,1)
    plt.plot(train_losses, marker='o'); plt.title("13 Train Loss")
    plt.subplot(1,2,2)
    plt.plot(val_accs,  marker='o'); plt.title("13 Val Acc")
    plt.tight_layout(); plt.show()

    torch.save(model.state_dict(), "model13.pth")
    print("[13] Saved model13.pth")

if __name__=="__main__":
    train_and_eval()
