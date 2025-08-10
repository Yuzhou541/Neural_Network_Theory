# cifar100_conv.py

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from Matrix.Matrix import Matrix as mm
import matplotlib.pyplot as plt

# 导入 conv→ReLU→pool→ReLU 模块（内部已用 Adam 更新 Wcnn, Wpool, b1, b2）
import conv_pool

# -------------------------------------------------------------------
# 1) 只用 conv_pool + 最后一层线性分类（手写 Adam，只更新非零元素）
# -------------------------------------------------------------------
class Model1:
    def __init__(self, m, n, p, num_classes, device=None):
        self.device = device or torch.device("cpu")
        self.p = p
        # 融合系数依旧用简单 SGD
        self.a = 1.0

        # 分类层参数——延迟初始化
        self.W_cls = None  # mm
        self.b_cls = None  # mm
        self.C = num_classes

        # —— 手写 Adam 的状态 ——#
        self.adam_t = 0
        self.m_W = None
        self.v_W = None
        self.m_b = None
        self.v_b = None
        # Adam 超参
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps   = 1e-8

    def forward(self, X:mm):
        # conv → ReLU → pool → ReLU
        y1 = conv_pool.one_forward(X, p=self.p)  # mm of shape (rows2, 1)

        # 延迟初始化分类层 & Adam buffers
        if self.W_cls is None:
            rows2 = y1.shape[0]
            self.W_cls = mm(
                torch.randn(self.C, rows2, device=self.device) * 0.01,
                device=self.device
            )
            self.b_cls = mm(
                torch.zeros(self.C, 1, device=self.device),
                device=self.device
            )
            # 初始化 Adam 动量、二阶矩
            self.adam_t = 0
            self.m_W = torch.zeros_like(self.W_cls.data)
            self.v_W = torch.zeros_like(self.W_cls.data)
            self.m_b = torch.zeros_like(self.b_cls.data)
            self.v_b = torch.zeros_like(self.b_cls.data)

        logits = self.W_cls.matmul(y1) + self.b_cls  # mm (C,1)
        return logits, (y1,)

    def backward(self, cache, label:int, lr:float):
        (y1,) = cache
        # 前向重算 logits
        logits = self.W_cls.matmul(y1) + self.b_cls    # mm (C,1)
        z = logits.data.flatten()                     # Tensor (C,)

        # CrossEntropy + softmax
        loss = torch.nn.CrossEntropyLoss()(z.unsqueeze(0),
                                           torch.tensor([label], device=self.device))
        prob = torch.nn.functional.softmax(z, dim=0)  # Tensor (C,)
        one_hot = torch.zeros_like(prob); one_hot[label] = 1.0
        dz = (prob - one_hot).view(-1,1)               # Tensor (C,1)

        # 分类层梯度
        gradW = dz.matmul(y1.data.t())  # Tensor (C, rows2)
        gradb = dz                      # Tensor (C, 1)

        # —— 用 Adam 更新 W_cls ——#
        self.adam_t += 1
        # m, v update
        m_W_new = self.beta1 * self.m_W + (1 - self.beta1) * gradW
        v_W_new = self.beta2 * self.v_W + (1 - self.beta2) * (gradW * gradW)
        # bias-corrected
        m_W_hat = m_W_new / (1 - self.beta1 ** self.adam_t)
        v_W_hat = v_W_new / (1 - self.beta2 ** self.adam_t)
        step_W  = lr * m_W_hat / (torch.sqrt(v_W_hat) + self.eps)
        # 只更新非零元素
        mask_W = (self.W_cls.data != 0).float()
        self.W_cls.data -= step_W * mask_W
        # 保存新的动量
        self.m_W, self.v_W = m_W_new, v_W_new

        # —— 用 Adam 更新 b_cls ——#
        m_b_new = self.beta1 * self.m_b + (1 - self.beta1) * gradb
        v_b_new = self.beta2 * self.v_b + (1 - self.beta2) * (gradb * gradb)
        m_b_hat = m_b_new / (1 - self.beta1 ** self.adam_t)
        v_b_hat = v_b_new / (1 - self.beta2 ** self.adam_t)
        step_b  = lr * m_b_hat / (torch.sqrt(v_b_hat) + self.eps)
        mask_b  = (self.b_cls.data != 0).float()
        self.b_cls.data -= step_b * mask_b
        self.m_b, self.v_b = m_b_new, v_b_new

        # 最后，把梯度传回 conv_pool（内部已用 Adam 更新 Wcnn,Wpool,b1,b2）
        dY1 = self.W_cls.data.t().matmul(dz)  # Tensor (rows2,1)
        conv_pool.one_backward(mm(dY1, device=self.device), lr)

        return loss.item()


# -------------------------------------------------------------------
# 2) 训练／验证／早停／LR 衰减／绘图
# -------------------------------------------------------------------
def train_and_eval():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, n, p, C = 32, 32, 2, 100  # CIFAR-100

    model = Model1(m, n, p, C, device=device)

    # 灰度化 → ToTensor → Normalize
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5071,), std=(0.2675,))
    ])
    full_train = datasets.CIFAR100('./data', train=True,  download=True, transform=transform)
    full_test  = datasets.CIFAR100('./data', train=False, download=True, transform=transform)

    SUB_TRAIN = len(full_train)
    SUB_TEST  = len(full_test)
    train_ds = Subset(full_train, list(range(SUB_TRAIN)))
    test_ds  = Subset(full_test,  list(range(SUB_TEST)))

    loader_tr = DataLoader(train_ds, batch_size=1, shuffle=True)
    loader_te = DataLoader(test_ds,  batch_size=1, shuffle=False)

    # 超参
    lr0               = 1e-3
    lr_decay_factor   = 0.9
    lr_decay_epoch    = 4
    early_stop_patience = 10
    epochs            = 150

    lr = lr0
    best_acc = 0.0
    no_imp   = 0
    train_losses = []
    val_accs     = []

    for ep in range(1, epochs+1):
        total_loss = 0.0
        for idx, (img, lbl) in enumerate(loader_tr, start=1):
            # img: [1,1,32,32] → squeeze→ [32,32]
            X = mm(img.squeeze(0).squeeze(0).to(device), device=device)

            logits, cache = model.forward(X)
            loss = model.backward(cache, lbl.item(), lr)
            total_loss += loss

            if idx % 200 == 0:
                print(f"[C100] Epoch {ep}, proc {idx}/{SUB_TRAIN}, loss={loss:.4f}")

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

        print(f"[C100] → Ep{ep:03d}: train_loss={avg_train:.4f}, val_acc={acc:.2%}, lr={lr:.1e}")

        # 早停
        if acc > best_acc + 1e-4:
            best_acc, no_imp = acc, 0
        else:
            no_imp += 1
            if no_imp >= early_stop_patience:
                print(f"[C100] Early stopping at epoch {ep} (best val_acc={best_acc:.2%})")
                break

        # LR 衰减
        if ep % lr_decay_epoch == 0:
            lr *= lr_decay_factor
            print(f"[C100] lr decayed → {lr:.1e}")

    # 绘制曲线
    plt.figure(figsize=(6,3))
    plt.subplot(1,2,1)
    plt.plot(train_losses, marker='o'); plt.title("Train Loss")
    plt.subplot(1,2,2)
    plt.plot(val_accs,     marker='o'); plt.title("Val Acc")
    plt.tight_layout()
    plt.show()

    # 保存所有可训练参数
    sd = {
        'Wcnn':  conv_pool.Wcnn.data,
        'Wpool': conv_pool.Wpool.data,
        'b1':    conv_pool.b1.data,
        'b2':    conv_pool.b2.data,
        'a':     model.a,
        'W_cls': model.W_cls.data,
        'b_cls': model.b_cls.data,
    }
    torch.save(sd, "model_cifar100.pth")
    print("[C100] Saved model_cifar100.pth")


# -------------------------------------------------------------------
# 3) 测试并加载
# -------------------------------------------------------------------
def test_and_load():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sd = torch.load("model_cifar100.pth", map_location=device)

    # 恢复 conv_pool 全局参数
    import conv_pool
    conv_pool.Wcnn  = mm(sd['Wcnn'],  device=device)
    conv_pool.Wpool = mm(sd['Wpool'], device=device)
    conv_pool.b1    = mm(sd['b1'],    device=device)
    conv_pool.b2    = mm(sd['b2'],    device=device)

    # 恢复分类层
    model = Model1(32, 32, 2, 100, device=device)
    model.a     = sd['a']
    model.W_cls = mm(sd['W_cls'],  device=device)
    model.b_cls = mm(sd['b_cls'], device=device)

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5071,), std=(0.2675,))
    ])
    ds = datasets.CIFAR100('./data', train=False, download=True, transform=transform)
    img, lbl = ds[0]
    X = mm(img.squeeze(0).squeeze(0).to(device), device=device)
    out, _ = model.forward(X)
    print("True:", lbl, " Pred:", torch.argmax(out.data).item())


if __name__ == "__main__":
    train_and_eval()
    test_and_load()
