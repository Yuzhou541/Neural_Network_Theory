# imagenet_cnn_fixed.py

import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import matplotlib.pyplot as plt
from multiprocessing import freeze_support

# ---------------------------------------------------
# 1. 全局配置
# ---------------------------------------------------
ROOT        = r"C:\Users\ROG\Desktop\MatrixNeuralNetwork\tiny-imagenet-200"
train_dir   = os.path.join(ROOT, "train")
val_images  = os.path.join(ROOT, "val", "images")
val_ann     = os.path.join(ROOT, "val", "val_annotations.txt")
test_dir    = os.path.join(ROOT, "test", "images")

num_classes    = 200
batch_size     = 128
lr0            = 1e-3
epochs         = 20
lr_decay       = 0.9
decay_every    = 5
patience       = 5
print_interval = 200  # 每200个 batch 输出一次

# 灰度均值/标准差（估算自 ImageNet）
gray_mean = (0.449,)
gray_std  = (0.226,)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------
# 2. 自定义验证集 Dataset
# ---------------------------------------------------
class TinyValGrayDataset(Dataset):
    """按 val_annotations.txt 加载 Tiny-ImageNet 验证集，输出灰度 Tensor"""
    def __init__(self, images_dir, ann_file, class_to_idx, transform=None):
        self.transform = transform
        self.samples   = []
        with open(ann_file, 'r') as f:
            for line in f:
                img_name, cls, *_ = line.strip().split('\t')
                if cls in class_to_idx:
                    self.samples.append((os.path.join(images_dir, img_name),
                                         class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        img = transforms.functional.rgb_to_grayscale(img, num_output_channels=1)
        if self.transform:
            img = self.transform(img)
        return img, label

# ---------------------------------------------------
# 3. 模型定义：一层灰度 CNN + FC
# ---------------------------------------------------
class OneLayerCNNGray(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.relu  = nn.ReLU(inplace=True)
        self.pool  = nn.MaxPool2d(2, 2)  # → 32×32×32
        self.fc    = nn.Linear(32 * 32 * 32, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# ---------------------------------------------------
# 4. 训练与验证逻辑
# ---------------------------------------------------
def main():
    # —— 数据管道 —— 
    train_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((64,64)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(64, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(gray_mean, gray_std),
    ])
    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True
    )

    val_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((64,64)),
        transforms.ToTensor(),
        transforms.Normalize(gray_mean, gray_std),
    ])
    val_ds = TinyValGrayDataset(
        images_dir=val_images,
        ann_file=val_ann,
        class_to_idx=train_ds.class_to_idx,
        transform=val_tf
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True
    )

    # —— 模型/损失/优化器 —— 
    model     = OneLayerCNNGray(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr0)

    train_losses, val_accs = [], []
    best_acc, no_improve   = 0.0, 0
    lr = lr0

    for epoch in range(1, epochs+1):
        # — 训练 —
        model.train()
        total_loss = 0.0
        for batch_idx, (imgs, labels) in enumerate(train_loader, start=1):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)

            if batch_idx % print_interval == 0:
                print(f"[Epoch {epoch:02d}] Batch {batch_idx}/{len(train_loader)} - Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(train_ds)
        train_losses.append(avg_loss)

        # — 验证 —
        model.eval()
        correct = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
        acc = correct / len(val_ds)
        val_accs.append(acc)

        print(f"Epoch {epoch:02d} completed. Train Loss: {avg_loss:.4f} | Val Acc: {acc:.2%} | LR: {lr:.1e}")

        # — 早停 & 保存最佳 —
        if acc > best_acc + 1e-4:
            best_acc, no_improve = acc, 0
            torch.save(model.state_dict(), "best_one_layer_cnn_gray.pth")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping (no improvement for {patience} epochs)")
                break

        # — 学习率衰减 —
        if epoch % decay_every == 0:
            lr *= lr_decay
            for g in optimizer.param_groups:
                g['lr'] = lr

    # —— 绘制曲线 ——
    plt.figure(figsize=(6,3))
    plt.subplot(1,2,1)
    plt.plot(train_losses, marker='o'); plt.title("Train Loss")
    plt.subplot(1,2,2)
    plt.plot(val_accs,   marker='o'); plt.title("Val Accuracy")
    plt.tight_layout()
    plt.show()

    # —— 对 Test 前 10 张做预测示例（无标签） ——
    idx2cls = {v:k for k,v in train_ds.class_to_idx.items()}
    model.load_state_dict(torch.load("best_one_layer_cnn_gray.pth", map_location=device))
    model.eval()
    for fn in sorted(os.listdir(test_dir))[:10]:
        path = os.path.join(test_dir, fn)
        img  = Image.open(path).convert('RGB')
        t    = val_tf(img).unsqueeze(0).to(device)  # [1,1,64,64]
        with torch.no_grad():
            pred = model(t).argmax(dim=1).item()
        print(f"{fn} → {idx2cls[pred]}")

if __name__ == "__main__":
    freeze_support()
    main()
