# cifar10_conv.py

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
# 1) 只用 conv_pool + 最后一层线性分类（Adam 优化）
# -------------------------------------------------------------------
class Model1:
    def __init__(self, m, n, p, num_classes, device=None):
        self.device = device or torch.device("cpu")
        self.p = p
        self.a = 1.0
        # final classifier params
        self.W_cls = None  # mm
        self.b_cls = None  # mm

        # --- Adam state for classifier ---
        self.adam_t = 0
        self.m_W   = None
        self.v_W   = None
        self.m_b   = None
        self.v_b   = None

        self.C = num_classes

    def forward(self, X:mm):
        y1 = conv_pool.one_forward(X, p=self.p)  # Matrix (rows2,1)
        if self.W_cls is None:
            rows2 = y1.shape[0]
            self.W_cls = mm(torch.randn(self.C, rows2, device=self.device)*0.01,
                            device=self.device)
            self.b_cls = mm(torch.zeros(self.C, 1, device=self.device),
                            device=self.device)
            # init Adam buffers
            self.m_W = torch.zeros_like(self.W_cls.data)
            self.v_W = torch.zeros_like(self.W_cls.data)
            self.m_b = torch.zeros_like(self.b_cls.data)
            self.v_b = torch.zeros_like(self.b_cls.data)
            self.adam_t = 0

        logits = self.W_cls.matmul(y1) + self.b_cls
        return logits, (y1,)

    def backward(self, cache, label, lr):
        y1, = cache
        logits = self.W_cls.matmul(y1) + self.b_cls
        z = logits.data.flatten()
        loss = torch.nn.CrossEntropyLoss()(z.unsqueeze(0),
                                           torch.tensor([label], device=self.device))

        prob = torch.nn.functional.softmax(z, dim=0)
        one_hot = torch.zeros_like(prob)
        one_hot[label] = 1.0
        dz = (prob - one_hot).view(-1, 1)

        gradW = dz.matmul(y1.data.t())   # torch.Tensor
        gradb = dz                       # torch.Tensor

        # --- Adam update for W_cls and b_cls ---
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        self.adam_t += 1

        # W_cls
        self.m_W = beta1*self.m_W + (1-beta1)*gradW
        self.v_W = beta2*self.v_W + (1-beta2)*(gradW**2)
        m_hat  = self.m_W / (1 - beta1**self.adam_t)
        v_hat  = self.v_W / (1 - beta2**self.adam_t)
        step_W = lr * m_hat / (torch.sqrt(v_hat) + eps)
        self.W_cls.data -= step_W

        # b_cls
        self.m_b = beta1*self.m_b + (1-beta1)*gradb
        self.v_b = beta2*self.v_b + (1-beta2)*(gradb**2)
        m_b_hat = self.m_b / (1 - beta1**self.adam_t)
        v_b_hat = self.v_b / (1 - beta2**self.adam_t)
        step_b  = lr * m_b_hat / (torch.sqrt(v_b_hat) + eps)
        self.b_cls.data -= step_b

        # back to conv_pool
        dY1 = self.W_cls.data.t().matmul(dz)  # torch.Tensor
        conv_pool.one_backward(mm(dY1, device=self.device), lr)

        return loss.item()

# -------------------------------------------------------------------
# 2) 训练／验证／早停／LR 衰减／绘图
# -------------------------------------------------------------------
def train_and_eval():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, n, p, C = 32, 32, 2, 10

    model = Model1(m, n, p, C, device=device)

    tfm = transforms.Compose([
        transforms.Grayscale(),
        transforms.ToTensor()
    ])
    full_train = datasets.CIFAR10('./data', train=True,  download=True, transform=tfm)
    full_test  = datasets.CIFAR10('./data', train=False, download=True, transform=tfm)

    SUB_TRAIN = 50000
    SUB_TEST  = int(SUB_TRAIN * len(full_test) / len(full_train))
    train_ds = Subset(full_train, list(range(SUB_TRAIN)))
    test_ds  = Subset(full_test,  list(range(SUB_TEST)))

    loader_tr = DataLoader(train_ds, batch_size=1, shuffle=True)
    loader_te = DataLoader(test_ds,  batch_size=1, shuffle=False)

    lr0           = 1e-3
    epochs        = 150
    lr_decay      = 0.7
    decay_epochs  = 4
    early_patience= 30

    lr = lr0
    best_acc = 0.0
    no_imp   = 0
    train_ls = []
    val_accs = []

    for ep in range(1, epochs+1):
        total_loss = 0.0
        for idx,(img,lbl) in enumerate(loader_tr,1):
            X = mm(img.squeeze(0).squeeze(0).to(device), device=device)
            logits,cache = model.forward(X)
            loss = model.backward(cache, lbl.item(), lr)
            total_loss += loss
            if idx%200==0:
                print(f"Epoch {ep}, proc {idx}/{SUB_TRAIN}, loss={loss:.4f}")

        avg = total_loss/SUB_TRAIN
        train_ls.append(avg)

        # eval
        correct=0
        with torch.no_grad():
            for img,lbl in loader_te:
                X = mm(img.squeeze(0).squeeze(0).to(device), device=device)
                out,_ = model.forward(X)
                if torch.argmax(out.data)==lbl.item(): correct+=1
        acc = correct/SUB_TEST
        val_accs.append(acc)

        print(f"→ Ep{ep:02d}: train_loss={avg:.4f}, val_acc={acc:.2%}, lr={lr:.1e}")

        if acc>best_acc+1e-4:
            best_acc, no_imp = acc, 0
        else:
            no_imp +=1
            if no_imp>= early_patience:
                print("Early stopping"); break

        if ep%decay_epochs==0:
            lr *= lr_decay
            print(f"lr decayed → {lr:.1e}")

    # plot
    plt.figure(figsize=(6,3))
    plt.subplot(1,2,1)
    plt.plot(train_ls,marker='o'); plt.title("Train Loss")
    plt.subplot(1,2,2)
    plt.plot(val_accs,marker='o'); plt.title("Val Acc")
    plt.tight_layout(); plt.show()

    # save
    sd = {
        'Wcnn':  conv_pool.Wcnn.data,
        'Wpool': conv_pool.Wpool.data,
        'b1':    conv_pool.b1.data,
        'b2':    conv_pool.b2.data,
        'a':     model.a,
        'W_cls': model.W_cls.data,
        'b_cls': model.b_cls.data,
    }
    torch.save(sd, "model1.pth")
    print("Saved model1.pth")

# -------------------------------------------------------------------
# 3) 测试并加载
# -------------------------------------------------------------------
def test_and_load():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sd = torch.load("model1.pth", map_location=device)

    import conv_pool
    conv_pool.Wcnn  = mm(sd['Wcnn'],  device=device)
    conv_pool.Wpool = mm(sd['Wpool'], device=device)
    conv_pool.b1    = mm(sd['b1'],    device=device)
    conv_pool.b2    = mm(sd['b2'],    device=device)

    model = Model1(32,32,2,10,device=device)
    model.a     = sd['a']
    model.W_cls = mm(sd['W_cls'],  device=device)
    model.b_cls = mm(sd['b_cls'],  device=device)

    tfm = transforms.Compose([transforms.Grayscale(),transforms.ToTensor()])
    ds = datasets.CIFAR10('./data', train=False, download=True, transform=tfm)
    img,lbl = ds[0]
    X = mm(img.squeeze(0).squeeze(0).to(device), device=device)
    out,_ = model.forward(X)
    print("True:",lbl,"Pred:",torch.argmax(out.data).item())

if __name__=="__main__":
    train_and_eval()
    test_and_load()
