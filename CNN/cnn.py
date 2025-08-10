import torch
import torchvision
import torchvision.transforms as transforms
from Matrix.Matrix import Matrix as mm
from CNN.matrixcnn import matrixcnn
from CNN.matrixpool import matrixpool

# 激活及其导数
def tanh_func(x): return torch.tanh(x)
def deriv_tanh(x): return 1 - torch.tanh(x)**2
def softmax(x):
    ex = torch.exp(x - torch.max(x))
    return ex / ex.sum(dim=0, keepdim=True)

# 对齐任意列向量 v 到长度 target
def align_vec(v: torch.Tensor, target: int, device):
    k, q = v.shape
    assert q==1
    if k < target:
        return torch.cat([v, torch.zeros((target-k,1),device=device)], dim=0)
    else:
        return v[:target]

# 对齐 X (p×1) 到 W 的列数 n
def align_input(X: torch.Tensor, W: torch.Tensor, device):
    p, _ = X.shape
    n = W.shape[1]
    return align_vec(X, n, device)

class LeNet5:
    def __init__(self, device):
        self.device = device
        self.Wcnn1 = [matrixcnn(32,32,5,1,device) for _ in range(6)]
        self.b1    = [mm(torch.randn(self.Wcnn1[i].shape()[0],1,device)) for i in range(6)]
        self.Wpool2= [matrixpool(28,28,2,device) for _ in range(6)]
        self.b2    = [mm(torch.randn(self.Wpool2[i].shape()[0],1,device)) for i in range(6)]
        self.Wcnn3 = [[matrixcnn(14,14,5,1,device) for _ in range(6)] for _ in range(16)]
        self.b3    = [mm(torch.randn(self.Wcnn3[i][0].shape()[0],1,device)) for i in range(16)]
        self.Wpool4= [matrixpool(10,10,2,device) for _ in range(16)]
        self.b4    = [mm(torch.randn(self.Wpool4[i].shape()[0],1,device)) for i in range(16)]
        self.Wc5   = mm(torch.randn(120,16*5*5,device))
        self.bc5   = mm(torch.randn(120,1,device))
        self.Wf6   = mm(torch.randn(84,120,device))
        self.bf6   = mm(torch.randn(84,1,device))
        self.Wout  = mm(torch.randn(10,84,device))
        self.bout  = mm(torch.randn(10,1,device))

    def forward(self, x):
        x_vec = mm(x.view(32*32,1))
        Y1=[]; Y2=[]; Y3=[]; Y4=[]
        for i in range(6):
            X1 = self.Wcnn1[i] @ x_vec + self.b1[i]
            Y1.append(X1.activate(tanh_func))
        for i in range(6):
            X2 = self.Wpool2[i] @ Y1[i] + self.b2[i]
            Y2.append(X2.activate(tanh_func))
        for i in range(16):
            s=None
            for j in range(6):
                t = self.Wcnn3[i][j] @ Y2[j]
                s = t if s is None else s + t
            s = s + self.b3[i]
            Y3.append(s.activate(tanh_func))
        for i in range(16):
            X4 = self.Wpool4[i] @ Y3[i] + self.b4[i]
            Y4.append(X4.activate(tanh_func))
        fc_in = torch.cat([y.data for y in Y4], dim=0)
        fc_in = align_vec(fc_in, 16*5*5, self.device)
        fc = mm(fc_in)
        X5 = self.Wc5 @ fc + self.bc5; Y5 = X5.activate(tanh_func)
        X6 = self.Wf6 @ Y5 + self.bf6; Y6 = X6.activate(tanh_func)
        Xo = self.Wout @ Y6 + self.bout
        logits = Xo.data; probs = softmax(logits)
        self.cache = {'Y1':Y1,'Y2':Y2,'Y3':Y3,'Y4':Y4,'fc':fc,'Y5':Y5,'Y6':Y6,'probs':probs}
        return logits, probs

    def backward(self, label, lr):
        probs = self.cache['probs']
        y_t = torch.zeros_like(probs); y_t[label]=1
        grad_o = probs - y_t
        # Out
        X6 = self.cache['Y6'].data
        X6 = align_input(X6, self.Wout.data, self.device)
        self.Wout.backward(X6, grad_o, lr)
        self.bout.backward(torch.ones_like(self.bout.data), grad_o, lr)
        # F6
        gY6 = (self.Wout.data.t() @ grad_o)
        gY6 = align_vec(gY6, self.cache['Y6'].data.shape[0], self.device) * deriv_tanh(self.cache['Y6'].data)
        self.Wf6.backward(align_input(self.cache['Y5'].data, self.Wf6.data, self.device), gY6, lr)
        self.bf6.backward(torch.ones_like(self.bf6.data), gY6, lr)
        # C5
        gY5 = (self.Wf6.data.t() @ gY6)
        gY5 = align_vec(gY5, self.cache['Y5'].data.shape[0], self.device) * deriv_tanh(self.cache['Y5'].data)
        self.Wc5.backward(align_input(self.cache['fc'].data, self.Wc5.data, self.device), gY5, lr)
        self.bc5.backward(torch.ones_like(self.bc5.data), gY5, lr)
        grad_fc = self.Wc5.data.t() @ gY5

        # split and align grads_Y4
        sizes = [y.data.shape[0] for y in self.cache['Y4']]
        grads_Y4=[]; idx=0
        for sz,y in zip(sizes,self.cache['Y4']):
            part = grad_fc[idx:idx+sz]; idx+=sz
            part = align_vec(part, y.data.shape[0], self.device)
            grads_Y4.append(part * deriv_tanh(y.data))

        # S4→C3
        grads_Y3=[]
        for i in range(16):
            grad_X = self.Wpool4[i].backward(align_input(self.cache['Y3'][i].data, self.Wpool4[i].data, self.device),
                                             grads_Y4[i], lr)
            self.b4[i].backward(torch.ones_like(self.b4[i].data), grads_Y4[i], lr)
            # align deriv Y3
            d3 = deriv_tanh(self.cache['Y3'][i].data)
            d3 = align_vec(d3, grad_X.shape[0], self.device)
            grads_Y3.append(grad_X * d3)

        # C3→S2
        grads_Y2=[torch.zeros_like(y.data) for y in self.cache['Y2']]
        for i in range(16):
            for j in range(6):
                X2 = align_input(self.cache['Y2'][j].data, self.Wcnn3[i][j].data, self.device)
                self.Wcnn3[i][j].backward(X2, grads_Y3[i], lr)
                grads_Y2[j] += self.Wcnn3[i][j].data.t() @ grads_Y3[i]
            self.b3[i].backward(torch.ones_like(self.b3[i].data), grads_Y3[i], lr)

        # S2→C1
        for j in range(6):
            gY2 = grads_Y2[j]
            gY2 = align_vec(gY2, self.cache['Y2'][j].data.shape[0], self.device) * deriv_tanh(self.cache['Y2'][j].data)
            grad_X1 = self.Wpool2[j].backward(align_input(self.cache['Y1'][j].data, self.Wpool2[j].data, self.device),
                                              gY2, lr)
            self.b2[j].backward(torch.ones_like(self.b2[j].data), gY2, lr)
            gY1 = align_vec(grad_X1, self.cache['Y1'][j].data.shape[0], self.device) * deriv_tanh(self.cache['Y1'][j].data)
            X1 = align_input(self.cache['Y1'][j].data, self.Wcnn1[j].data, self.device)
            self.Wcnn1[j].backward(X1, gY1, lr)
            self.b1[j].backward(torch.ones_like(self.b1[j].data), gY1, lr)

def train_and_test_lenet5(lr=0.01, epochs=1):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([transforms.Pad(2), transforms.ToTensor(), lambda x:x.to(device)])
    train_ds = torchvision.datasets.MNIST('./data',True,transform,download=True)
    test_ds  = torchvision.datasets.MNIST('./data',False,transform,download=True)
    train_loader = torch.utils.data.DataLoader(train_ds,1,shuffle=True)
    test_loader  = torch.utils.data.DataLoader(test_ds,1,shuffle=False)
    model = LeNet5(device)
    for ep in range(epochs):
        for img,label in train_loader:
            img=img.squeeze(0)
            model.forward(img.view(32,32))
            model.backward(label.item(),lr)
        print(f"Epoch {ep+1} done")
    correct=0; total=0
    with torch.no_grad():
        for img,label in test_loader:
            img=img.squeeze(0)
            _,probs=model.forward(img.view(32,32))
            if probs.argmax().item()==label.item(): correct+=1
            total+=1
    print("Test acc:",correct/total)

if __name__=="__main__":
    train_and_test_lenet5(0.01,1)
