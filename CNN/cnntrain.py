import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from Matrix.Matrix import Matrix
from CNN.matrixcnn import matrixcnn
from CNN.matrixpool import matrixpool

# 定义激活函数及其导数（这里采用 tanh）
def tanh(x):
    return torch.tanh(x)

def tanh_deriv(x):
    # 这里 x 为 pre_output，即 W * X；注意导数为 1 - tanh(x)^2
    return 1 - torch.tanh(x)**2

# 软最大（softmax）函数（针对列向量）
def softmax(x):
    # x 是 (10,1)，计算 softmax 对每列（仅一列）生效
    ex = torch.exp(x - torch.max(x))
    return ex / ex.sum(dim=0, keepdim=True)

# 全连接层使用 Matrix 类，但我们需要指定维度
# 这里 W_fc 的维度为 (10, feature_dim), feature_dim = conv_out_dim + pool_out_dim
# 对于 MNIST：28x28=784
# 设卷积层参数：m=28, n=28, r=5  -> conv_out_dim = 784 - ((5-1)*29) = 784 - 116 = 668.
# 设池化层参数：m=28, n=28, p=2  -> pool_out_dim = 784/(2*2) = 784/4 = 196.
# 则 feature_dim = 668 + 196 = 864.
def init_full_connected(feature_dim, num_classes, device):
    # 随机初始化权重
    W = torch.randn(num_classes, feature_dim, dtype=torch.float32, device=device) * 0.1
    return Matrix(W, device=device)

def one_hot(label, num_classes=10, device=torch.device("cpu")):
    v = torch.zeros((num_classes, 1), dtype=torch.float32, device=device)
    v[label] = 1.0
    return v

def cnn_train():
    # 超参数设置
    num_epochs = 1      # 为演示，此处训练1个epoch；实际可增加到更多
    lr_fc = 0.01
    lr_cnn = 0.001
    lr_pool = 0.001
    # MNIST图像为28x28；使用如下参数：
    m, n = 28, 28
    r = 5    # 卷积核尺寸参数
    p = 2    # 池化分组参数

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 加载 MNIST 数据集（训练集）
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    # 为便于手动逐样本更新，此处我们采用小批量（或逐样本）
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=1, shuffle=True)

    # 初始化各层参数：
    # 卷积层：W_cnn 使用 matrixcnn，尺寸 (668,784)
    W_cnn = matrixcnn(m, n, r, device=device)
    # 设置卷积层的激活函数及导数： tanh
    W_cnn.activation = tanh
    W_cnn.activation_deriv = tanh_deriv

    # 池化层：W_pool 使用 matrixpool，尺寸 (196,784)
    W_pool = matrixpool(m, n, p, device=device)
    # 对池化层，假设不使用激活函数，因此 activation 保持为 None

    # 全连接层： W_fc 使用 Matrix 类，尺寸 (10,864)
    feature_dim = 668 + 196  # 864
    num_classes = 10
    W_fc = init_full_connected(feature_dim, num_classes, device)

    # 训练循环（逐样本训练）
    total_samples = 1000  # 为演示，训练1000个样本
    sample_count = 0
    total_loss = 0.0

    for epoch in range(num_epochs):
        for i, (img, label) in enumerate(train_loader):
            if sample_count >= total_samples:
                break
            # img: (1,28,28); 先展平成列向量 X (784,1)
            X = img.view(28*28, 1).to(device)  # (784,1)
            # 前向传播：
            # 1. 卷积过程： Z_conv = W_cnn * X, then apply activation (tanh)
            Z_conv = W_cnn.data @ X    # (668,1)
            A_conv = tanh(Z_conv)      # (668,1)
            # 2. 池化过程： Z_pool = W_pool * X, 这里不加激活
            A_pool = W_pool.data @ X   # (196,1)
            # 3. 特征级联：
            f = torch.cat([A_conv, A_pool], dim=0)  # (668+196,1)= (864,1)
            # 4. 全连接过程： Y_fc = W_fc * f, 得到原始分类分数 (10,1)
            Y_fc = W_fc.data @ f        # (10,1)
            # 计算 softmax
            probs = softmax(Y_fc)       # (10,1)
            # 计算交叉熵损失，loss = -log(probs[label])
            onehot = one_hot(label, num_classes=num_classes, device=device)
            loss = -torch.log(torch.clamp(probs[label], min=1e-6))
            total_loss += loss.item()

            # 反向传播：
            # 1. 对全连接层：
            # 交叉熵损失梯度对原始分数 Y_fc: grad = probs - onehot, (10,1)
            grad_Y_fc = probs - onehot  # (10,1)
            # 更新 W_fc: 使用 W_fc.backward( f, grad_Y_fc, lr_fc )
            W_fc.backward(f, grad_Y_fc, lr_fc)
            # 计算梯度传递到特征层： grad_f = W_fc^T * grad_Y_fc, (864,1)
            grad_f = W_fc.data.t() @ grad_Y_fc

            # 2. 分割梯度：
            grad_conv = grad_f[:668]  # (668,1)
            grad_pool = grad_f[668:]  # (196,1)

            # 更新卷积层 W_cnn:
            W_cnn.backward(X, grad_conv, lr_cnn)
            # 更新池化层 W_pool:
            W_pool.backward(X, grad_pool, lr_pool)

            sample_count += 1
            if sample_count % 100 == 0:
                print(f"Processed {sample_count} samples, avg loss so far: {total_loss/sample_count:.4f}")

    print("Training complete. Average loss:", total_loss/total_samples)

    # 测试部分：对测试集进行简单验证
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, transform=transform, download=True)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=1, shuffle=False)
    correct = 0
    total = 0
    with torch.no_grad():
        for img, label in test_loader:
            X = img.view(28*28, 1).to(device)
            # 前向传播
            Z_conv = W_cnn.data @ X
            A_conv = tanh(Z_conv)
            A_pool = W_pool.data @ X
            f = torch.cat([A_conv, A_pool], dim=0)
            Y_fc = W_fc.data @ f
            # 预测类别：取最大概率
            pred = Y_fc.argmax(dim=0).item()
            total += 1
            if pred == label:
                correct += 1
            # 为演示，只测试前1000个样本
            if total >= 1000:
                break
    print(f"Test accuracy on 1000 samples: {100*correct/total:.2f}%")

if __name__ == "__main__":
    cnn_train()
