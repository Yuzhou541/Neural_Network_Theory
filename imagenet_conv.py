# imagenet_conv.py

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from PIL import Image
from Matrix.Matrix import Matrix as mm
import matplotlib.pyplot as plt

import conv_pool  # 已在 conv_pool.py 中用 Adam 更新 Wcnn, Wpool, b1, b2

# -------------------------------------------------------------------
# 1) 只用 conv_pool + 最后一层线性分类（手写 Adam，仅更新非零元素）
# -------------------------------------------------------------------
class Model1:
    def __init__(self, H, W, p, num_classes, device=None):
        self.device = device or torch.device("cpu")
        self.p = p
        self.a = 1.0

        # 分类层参数
        self.W_cls = None  # mm
        self.b_cls = None  # mm
        self.C     = num_classes

        # Adam 状态
        self.adam_t = 0
        self.m_W = None
        self.v_W = None
        self.m_b = None
        self.v_b = None
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps   = 1e-8

    def forward(self, X:mm):
        # X.data.shape 必须是 (H, W)
        y1 = conv_pool.one_forward(X, p=self.p)  # (rows2,1)
        if self.W_cls is None:
            rows2 = y1.shape[0]
            self.W_cls = mm(torch.randn(self.C, rows2, device=self.device)*0.01,
                            device=self.device)
            self.b_cls = mm(torch.zeros(self.C, 1, device=self.device),
                            device=self.device)
            # init Adam buffers
            self.adam_t = 0
            self.m_W = torch.zeros_like(self.W_cls.data)
            self.v_W = torch.zeros_like(self.W_cls.data)
            self.m_b = torch.zeros_like(self.b_cls.data)
            self.v_b = torch.zeros_like(self.b_cls.data)

        logits = self.W_cls.matmul(y1) + self.b_cls  # (C,1)
        return logits, (y1,)

    def backward(self, cache, label:int, lr:float):
        (y1,) = cache
        logits = self.W_cls.matmul(y1) + self.b_cls
        z = logits.data.flatten()
        loss = torch.nn.CrossEntropyLoss()(z.unsqueeze(0),
                                           torch.tensor([label], device=self.device))
        prob = torch.nn.functional.softmax(z, dim=0)
        one_hot = torch.zeros_like(prob); one_hot[label] = 1.0
        dz = (prob - one_hot).view(-1,1)

        # grad 分类层
        gradW = dz.matmul(y1.data.t())  # Tensor
        gradb = dz                      # Tensor

        # —— Adam update for W_cls ——#
        self.adam_t += 1
        m_W_new = self.beta1 * self.m_W + (1 - self.beta1) * gradW
        v_W_new = self.beta2 * self.v_W + (1 - self.beta2) * (gradW*gradW)
        m_W_hat = m_W_new / (1 - self.beta1**self.adam_t)
        v_W_hat = v_W_new / (1 - self.beta2**self.adam_t)
        step_W  = lr * m_W_hat / (torch.sqrt(v_W_hat) + self.eps)
        mask_W  = (self.W_cls.data != 0).float()
        self.W_cls.data -= step_W * mask_W
        self.m_W, self.v_W = m_W_new, v_W_new

        # —— Adam update for b_cls ——#
        m_b_new = self.beta1 * self.m_b + (1 - self.beta1) * gradb
        v_b_new = self.beta2 * self.v_b + (1 - self.beta2) * (gradb*gradb)
        m_b_hat = m_b_new / (1 - self.beta1**self.adam_t)
        v_b_hat = v_b_new / (1 - self.beta2**self.adam_t)
        step_b  = lr * m_b_hat / (torch.sqrt(v_b_hat) + self.eps)
        mask_b  = (self.b_cls.data != 0).float()
        self.b_cls.data -= step_b * mask_b
        self.m_b, self.v_b = m_b_new, v_b_new

        # back to conv_pool (内部已有 Adam 更新)
        dY1 = self.W_cls.data.t().matmul(dz)
        conv_pool.one_backward(mm(dY1, device=self.device), lr)

        return loss.item()


# -------------------------------------------------------------------
# 2) 自定义 Tiny-ImageNet 验证集 Dataset
# -------------------------------------------------------------------
class TinyValDataset(torch.utils.data.Dataset):
    def __init__(self, images_dir, ann_file, class_to_idx, transform=None):
        self.transform = transform
        self.samples = []
        with open(ann_file, 'r') as f:
            for line in f:
                img, cls, *_ = line.strip().split('\t')
                if cls in class_to_idx:
                    path = os.path.join(images_dir, img)
                    label = class_to_idx[cls]
                    self.samples.append((path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        # 灰度化 + ToTensor
        img = transforms.functional.rgb_to_grayscale(img, num_output_channels=1)
        img = transforms.functional.to_tensor(img)
        if self.transform:
            img = self.transform(transforms.functional.to_pil_image(img))
        return img.squeeze(0), label  # 返回 (H,W), label


# -------------------------------------------------------------------
# 3) 训练/验证/早停/LR 衰减/绘图/保存
# -------------------------------------------------------------------
def train_and_eval():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ROOT      = r"C:\Users\ROG\Desktop\MatrixNeuralNetwork\tiny-imagenet-200"
    train_dir = os.path.join(ROOT, "train")
    val_img   = os.path.join(ROOT, "val", "images")
    val_ann   = os.path.join(ROOT, "val", "val_annotations.txt")
    H, W, p, C = 64, 64, 2, 200

    model = Model1(H, W, p, C, device=device)

    # train
    tf_train = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ])
    train_ds = datasets.ImageFolder(train_dir, transform=tf_train)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)

    # val
    tf_val = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ])
    val_ds = TinyValDataset(val_img, val_ann, train_ds.class_to_idx, transform=tf_val)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    # 超参
    lr0 = 1e-3; lr = lr0
    epochs = 20
    lr_decay_factor = 0.9
    lr_decay_epoch  = 5
    early_stop_patience = 5

    best_acc, no_improve = 0.0, 0
    train_losses, val_accs = [], []

    N_train = len(train_ds)
    N_val   = len(val_ds)

    for ep in range(1, epochs+1):
        total_loss = 0.0
        for idx, (img, lbl) in enumerate(train_loader, start=1):
            # img: Tensor (1,H,W) → squeeze batch & channel → (H,W)
            X = img.squeeze(0).squeeze(0).to(device)
            X = mm(X, device=device)

            logits, cache = model.forward(X)
            loss = model.backward(cache, lbl, lr)
            total_loss += loss

            if idx % 200 == 0:
                print(f"[TINY] Epoch {ep}, proc {idx}/{N_train}, loss={loss:.4f}")

        avg_train = total_loss / N_train
        train_losses.append(avg_train)

        # 验证
        correct = 0
        with torch.no_grad():
            for img, lbl in val_loader:
                Xv = img.squeeze(0).squeeze(0).to(device)
                Xv = mm(Xv, device=device)
                out, _ = model.forward(Xv)
                if torch.argmax(out.data.flatten()).item() == lbl:
                    correct += 1
        acc = correct / N_val
        val_accs.append(acc)

        print(f"[TINY] → Ep{ep:02d}: train_loss={avg_train:.4f}, val_acc={acc:.2%}, lr={lr:.1e}")

        if acc > best_acc + 1e-4:
            best_acc, no_improve = acc, 0
        else:
            no_improve += 1
            if no_improve >= early_stop_patience:
                print(f"[TINY] Early stopping at epoch {ep} (best val_acc={best_acc:.2%})")
                break

        if ep % lr_decay_epoch == 0:
            lr *= lr_decay_factor
            print(f"[TINY] lr decayed → {lr:.1e}")

    # 绘图
    plt.figure(figsize=(6,3))
    plt.subplot(1,2,1)
    plt.plot(train_losses, marker='o'); plt.title("Train Loss")
    plt.subplot(1,2,2)
    plt.plot(val_accs,     marker='o'); plt.title("Val Acc")
    plt.tight_layout(); plt.show()

    # 保存参数
    sd = {
        'Wcnn':  conv_pool.Wcnn.data,
        'Wpool': conv_pool.Wpool.data,
        'b1':    conv_pool.b1.data,
        'b2':    conv_pool.b2.data,
        'a':     model.a,
        'W_cls': model.W_cls.data,
        'b_cls': model.b_cls.data,
    }
    torch.save(sd, "model_tiny_imagenet.pth")
    print("[TINY] Saved model_tiny_imagenet.pth")


# -------------------------------------------------------------------
# 4) 加载 + 测试前10张 test/images
# -------------------------------------------------------------------
def test_and_load():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ROOT = r"C:\Users\ROG\Desktop\MatrixNeuralNetwork\tiny-imagenet-200"
    sd = torch.load("model_tiny_imagenet.pth", map_location=device)

    import conv_pool
    conv_pool.Wcnn  = mm(sd['Wcnn'],  device=device)
    conv_pool.Wpool = mm(sd['Wpool'], device=device)
    conv_pool.b1    = mm(sd['b1'],    device=device)
    conv_pool.b2    = mm(sd['b2'],    device=device)

    model = Model1(64,64,2,200, device=device)
    model.a     = sd['a']
    model.W_cls = mm(sd['W_cls'],  device=device)
    model.b_cls = mm(sd['b_cls'], device=device)

    test_img_dir = os.path.join(ROOT, "test", "images")
    files = sorted(os.listdir(test_img_dir))[:10]
    idx2wnid = {v:k for k,v in datasets.ImageFolder(os.path.join(ROOT,"train")).class_to_idx.items()}

    tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor()
    ])
    for fn in files:
        path = os.path.join(test_img_dir, fn)
        img = Image.open(path).convert('RGB')
        t = tf(img).squeeze(0).squeeze(0).to(device)
        Xp = mm(t, device=device)
        out,_ = model.forward(Xp)
        pred = idx2wnid[torch.argmax(out.data).item()]
        print(f"{fn} → {pred}")


if __name__ == "__main__":
    train_and_eval()
    test_and_load()
