# wikitext2_lm.py

import os, math, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from Matrix.Matrix import Matrix
import matplotlib.pyplot as plt

# -------------------------------------------------------------------
# 1) 数据集与词表
# -------------------------------------------------------------------
DATA_ROOT    = os.path.join(os.path.dirname(__file__), "data", "wikitext-2")
TRAIN_TOKENS = os.path.join(DATA_ROOT, "wiki.train.tokens")

def tokenize(text):
    return text.strip().split()

# 先统计词频，build vocab（只保留出现>=2次的词）
from collections import Counter
counter = Counter()
with open(TRAIN_TOKENS, encoding='utf-8') as f:
    for line in f:
        counter.update(tokenize(line.lower()))

vocab = {"<unk>":0, "<pad>":1}
for w,c in counter.items():
    if c >= 2:
        vocab[w] = len(vocab)
UNK, PAD = vocab["<unk>"], vocab["<pad>"]

class WikiText2LM(Dataset):
    def __init__(self, path, seq_len=32):
        tokens = []
        with open(path, encoding='utf-8') as f:
            for line in f:
                tokens += tokenize(line.lower())
        self.ids     = [vocab.get(w, UNK) for w in tokens]
        self.seq_len = seq_len

    def __len__(self):
        return len(self.ids) - self.seq_len

    def __getitem__(self, i):
        x = torch.tensor(self.ids[i : i + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.ids[i+1 : i + self.seq_len + 1], dtype=torch.long)
        return x, y

# -------------------------------------------------------------------
# 2) Transformer LM 模型（单层示例）
# -------------------------------------------------------------------
class LinearMatrix(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        W = torch.randn(out_feats, in_feats) * 0.02
        b = torch.zeros(out_feats, 1)
        self.W = Matrix(W)
        self.b = Matrix(b)
    def forward(self, X: Matrix) -> Matrix:
        return self.W.matmul(X).add(self.b)

class SingleHeadSelfAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.Wq = LinearMatrix(d_model, d_model)
        self.Wk = LinearMatrix(d_model, d_model)
        self.Wv = LinearMatrix(d_model, d_model)
        self.Wo = LinearMatrix(d_model, d_model)
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # X: (B, L, D)
        B,L,D = X.shape
        Xf    = X.permute(2,0,1).reshape(D, B*L)
        MX    = Matrix(Xf)

        Q = self.Wq(MX).data.reshape(D,B,L).permute(1,2,0)  # (B,L,D)
        K = self.Wk(MX).data.reshape(D,B,L).permute(1,2,0)
        V = self.Wv(MX).data.reshape(D,B,L).permute(1,2,0)

        scores = (Q @ K.transpose(1,2)) / math.sqrt(D)   # (B,L,L)
        A      = F.softmax(scores, dim=-1)
        Z      = A @ V                                   # (B,L,D)

        Zf = Z.permute(2,0,1).reshape(D, B*L)
        YO = self.Wo(Matrix(Zf)).data                    # (D, B*L)
        return YO.reshape(D,B,L).permute(1,2,0)           # (B,L,D)

class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model, dim_ff, max_len, num_layers=1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0)/d_model))
        pe[:,0::2] = torch.sin(pos*div)
        pe[:,1::2] = torch.cos(pos*div)
        self.pos_enc = pe.unsqueeze(0)  # (1,L,D)

        self.self_attn = SingleHeadSelfAttention(d_model)
        self.norm1     = nn.LayerNorm(d_model)
        self.ffn       = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.ReLU(inplace=True),
            nn.Linear(dim_ff, d_model)
        )
        self.norm2     = nn.LayerNorm(d_model)

        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # x: (B,L)
        B,L = x.shape
        H   = self.embed(x) + self.pos_enc[:,:L,:].to(x.device)  # (B,L,D)
        SA  = self.self_attn(H)
        H   = self.norm1(H + SA)
        FF  = self.ffn(H)
        H   = self.norm2(H + FF)  # (B,L,D)
        return self.fc_out(H)     # (B,L,V)

# -------------------------------------------------------------------
# 3) 训练循环（每200 batch 打印一次 loss）
# -------------------------------------------------------------------
def train_lm():
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len   = 64
    batch_sz  = 128
    d_model   = 128
    dim_ff    = 256
    epochs    = 5
    lr        = 1e-3

    # 数据加载
    train_ds  = WikiText2LM(TRAIN_TOKENS, seq_len=seq_len)
    loader    = DataLoader(train_ds, batch_size=batch_sz,
                           shuffle=True, num_workers=2, drop_last=True)

    # 模型、损失、优化
    model     = TransformerLM(len(vocab), d_model, dim_ff,
                              max_len=seq_len).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    all_losses = []
    for ep in range(1, epochs+1):
        model.train()
        running_loss = 0.0
        for idx, (xb, yb) in enumerate(loader, start=1):
            xb, yb = xb.to(device), yb.to(device)  # (B,L), (B,L)
            logits = model(xb)                      # (B,L,V)
            loss   = criterion(
                logits.view(-1, logits.size(-1)),
                yb.view(-1)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            # 每200个batch打印一次当前avg loss
            if idx % 200 == 0:
                avg = running_loss / idx
                print(f"Epoch {ep:02d} | step {idx}/{len(loader)} | avg_loss={avg:.4f}")

        epoch_loss = running_loss / len(loader)
        all_losses.append(epoch_loss)
        print(f"→ End Epoch {ep:02d}: Avg Train Loss = {epoch_loss:.4f}\n")

    # 画损失曲线
    plt.figure(figsize=(6,4))
    plt.plot(all_losses, marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Avg Train Loss")
    plt.title("WikiText-2 Transformer LM")
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    train_lm()
