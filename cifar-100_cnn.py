import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from multiprocessing import freeze_support

# 1. 超参数
batch_size     = 128
learning_rate  = 0.1        # 初始 lr
weight_decay   = 5e-4       # L2 正则
num_epochs     = 200
lr_milestones  = [60, 120, 160]
lr_gamma       = 0.2
max_grad_norm  = 1.0        # 梯度裁剪
patience       = 10         # 早停耐心值

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. 数据预处理与加载
transform_train = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),        # <<< 修改：先转灰度
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5071,), std=(0.2675,)), # 单通道 normalize
])
transform_test = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),        # <<< 修改：先转灰度
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5071,), std=(0.2675,)),
])

train_dataset = torchvision.datasets.CIFAR100(
    root='./data', train=True, download=True, transform=transform_train)
test_dataset  = torchvision.datasets.CIFAR100(
    root='./data', train=False, download=True, transform=transform_test)

train_loader = DataLoader(train_dataset, batch_size=batch_size,
                          shuffle=True,  num_workers=4, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=batch_size,
                          shuffle=False, num_workers=4, pin_memory=True)

# 3. 模型定义：一层卷积 + 池化 + 全连接
class OneLayerCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # <<< 修改：输入通道从3改为1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.relu  = nn.ReLU(inplace=True)
        self.pool  = nn.MaxPool2d(kernel_size=2, stride=2)  # [B,32,16,16]
        self.fc    = nn.Linear(32 * 16 * 16, 100)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

model = OneLayerCNN().to(device)

# 4. 损失函数与优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(
    model.parameters(),
    lr=learning_rate,
    weight_decay=weight_decay
)
scheduler = optim.lr_scheduler.MultiStepLR(
    optimizer,
    milestones=lr_milestones,
    gamma=lr_gamma
)

# 5. 训练与测试函数
def train_epoch(epoch):
    model.train()
    total_loss = 0.0
    total, correct = 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        total  += labels.size(0)
        correct+= preds.eq(labels).sum().item()

    avg_loss = total_loss / total
    acc      = 100. * correct / total
    print(f"Epoch {epoch:3d} | Train Loss: {avg_loss:.4f} | Train Acc: {acc:5.2f}% | LR: {scheduler.get_last_lr()[0]:.1e}")
    return avg_loss, acc

def eval_epoch(epoch):
    model.eval()
    total_loss = 0.0
    total, correct = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            total  += labels.size(0)
            correct+= preds.eq(labels).sum().item()

    avg_loss = total_loss / total
    acc      = 100. * correct / total
    print(f"Epoch {epoch:3d} |  Test Loss: {avg_loss:.4f} |  Test Acc: {acc:5.2f}%")
    return avg_loss, acc

# 6. 主循环：带早停
if __name__ == '__main__':
    freeze_support()
    best_acc   = 0.0
    no_improve = 0

    for epoch in range(1, num_epochs + 1):
        train_epoch(epoch)
        _, val_acc = eval_epoch(epoch)
        scheduler.step()

        # 早停逻辑
        if val_acc > best_acc + 1e-4:
            best_acc, no_improve = val_acc, 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered after {epoch} epochs (best val acc: {best_acc:.2f}%)")
                break

    # 保存模型
    torch.save(model.state_dict(), 'one_layer_cnn_cifar100_gray.pth')
    print("训练完毕，模型已保存为 one_layer_cnn_cifar100_gray.pth")
