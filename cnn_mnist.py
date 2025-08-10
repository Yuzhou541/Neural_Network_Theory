import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision
from torchvision import transforms
from multiprocessing import freeze_support
import matplotlib.pyplot as plt

# -----------------------------
# 超参数
# -----------------------------
batch_size    = 64
learning_rate = 1e-3
num_epochs    = 150
patience      = 10  # 早停容忍的 epoch 数

# -----------------------------
# 数据准备
# -----------------------------
transform = transforms.Compose([transforms.ToTensor()])
full_train = torchvision.datasets.MNIST(root='./data', train=True,  download=True, transform=transform)
full_test  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# 用一小部分做训练和验证示例
train_subset, _ = random_split(full_train, [6000, len(full_train) - 6000])
val_subset,   _ = random_split(full_test,  [1000, len(full_test)  - 1000])

train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,  num_workers=2)
val_loader   = DataLoader(val_subset,   batch_size=batch_size, shuffle=False, num_workers=2)

# -----------------------------
# 模型定义
# -----------------------------
class OneLayerCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.pool  = nn.MaxPool2d(2, 2)
        self.fc    = nn.Linear(32 * 14 * 14, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# -----------------------------
# 训练 + 验证 + 早停 + 绘图
# -----------------------------
def main():
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model     = OneLayerCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)

    best_acc   = 0.0
    no_improve = 0
    train_losses = []
    val_accs     = []

    for epoch in range(1, num_epochs + 1):
        # —— 训练 —— #
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        avg_loss = running_loss / len(train_subset)
        train_losses.append(avg_loss)

        # —— 验证 —— #
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total   += labels.size(0)
        acc = correct / total
        val_accs.append(acc)

        # —— 打印信息 —— #
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:03d} | Train Loss: {avg_loss:.4f} | Val Acc: {acc:.2%} | LR: {current_lr:.1e}")

        # —— 早停 —— #
        if acc > best_acc + 1e-4:
            best_acc, no_improve = acc, 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping (no improvement in {patience} epochs)")
                break

    # —— 绘制训练曲线 —— #
    epochs = list(range(1, len(train_losses) + 1))
    plt.figure(figsize=(8,3))
    plt.subplot(1,2,1)
    plt.plot(epochs, train_losses, marker='o')
    plt.title("Train Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.subplot(1,2,2)
    plt.plot(epochs, val_accs, marker='o')
    plt.title("Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.tight_layout()
    plt.show()

    # —— 最终测试 —— #
    # （这里我们直接复用验证集做演示；如需用全测试集，可自行加载 full_test 并 DataLoader）
    print(f"Best Val Acc achieved: {best_acc:.2%}")

if __name__ == '__main__':
    freeze_support()  # Windows 多进程需要
    main()
