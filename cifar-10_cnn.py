# train_cifar10_gray.py

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# 1. 超参数
batch_size    = 128
learning_rate = 1e-3
num_epochs    = 150
device        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. 数据预处理与加载
# 灰度图像的均值和标准差（可根据需要调整或重新计算）
mean = (0.449,)
std  = (0.226,)

transform_train = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),       # 转灰度
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

transform_test = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

train_dataset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform_train)
test_dataset  = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform_test)

train_loader = DataLoader(train_dataset, batch_size=batch_size,
                          shuffle=True,  num_workers=4, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=batch_size,
                          shuffle=False, num_workers=4, pin_memory=True)

# 3. 模型定义：一层单通道卷积 + 池化 + 全连接
class OneLayerCNN(nn.Module):
    def __init__(self):
        super(OneLayerCNN, self).__init__()
        # 输入 1×32×32，输出 32 通道
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32,
                               kernel_size=3, padding=1)
        self.relu  = nn.ReLU(inplace=True)
        # 池化后尺寸 32×16×16
        self.pool  = nn.MaxPool2d(kernel_size=2, stride=2)
        # 全连接层：32×16×16 → 10 类
        self.fc    = nn.Linear(32 * 16 * 16, 10)

    def forward(self, x):
        x = self.conv1(x)         # [B,32,32,32]
        x = self.relu(x)
        x = self.pool(x)          # [B,32,16,16]
        x = x.view(x.size(0), -1) # 展平为 [B, 32*16*16]
        x = self.fc(x)            # [B,10]
        return x

model = OneLayerCNN().to(device)

# 4. 损失函数与优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=learning_rate)

# 5. 训练函数
def train(epoch):
    model.train()
    running_loss = 0.0
    total, correct = 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc  = 100. * correct / total
    print(f"Epoch {epoch:2d} | Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:5.2f}%")

# 6. 测试函数
def test(epoch):
    model.eval()
    running_loss = 0.0
    total, correct = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            total += labels.size(0)
            correct += preds.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc  = 100. * correct / total
    print(f"Epoch {epoch:2d} |  Test Loss: {epoch_loss:.4f} |  Test Acc: {epoch_acc:5.2f}%")

# 7. 主循环
if __name__ == '__main__':
    for epoch in range(1, num_epochs + 1):
        train(epoch)
        test(epoch)
    # 保存模型
    torch.save(model.state_dict(), 'one_layer_cnn_cifar10_gray.pth')
    print("训练完毕，模型已保存为 one_layer_cnn_cifar10_gray.pth")
