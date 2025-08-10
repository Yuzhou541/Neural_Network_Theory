import os, math, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from Matrix.Matrix import Matrix
import matplotlib.pyplot as plt
from collections import Counter

# ─────────────────────────────────────────────────────────────────────────────
# 1) 数据集与词表
# ─────────────────────────────────────────────────────────────────────────────
DATA_ROOT    = os.path.join(os.path.dirname(__file__), "data", "ptb")
TRAIN_TOKENS = os.path.join(DATA_ROOT, "ptb.train.txt")
VALID_TOKENS = os.path.join(DATA_ROOT, "ptb.valid.txt")
TEST_TOKENS  = os.path.join(DATA_ROOT, "ptb.test.txt")

def tokenize(line):
    return line.strip().lower().split()

# 构建 vocab（只保留出现 >=2 次的词）
counter = Counter()
with open(TRAIN_TOKENS, encoding='utf-8') as f:
    for line in f:
        counter.update(tokenize(line))
vocab = {"<unk>":0, "<pad>":1}
for w,c in counter.items():
    if c >= 2:
        vocab[w] = len(vocab)
UNK, PAD = vocab["<unk>"], vocab["<pad>"]

class PennTreebankLM(Dataset):
    def __init__(self, path, seq_len=64):
        tokens = []
        with open(path, encoding='utf-8') as f:
            for line in f:
                tokens += tokenize(line)
        self.ids = [vocab.get(w, UNK) for w in tokens]
        self.seq_len = seq_len

    def __len__(self):
        return len(self.ids) - self.seq_len

    def __getitem__(self, i):
        x = torch.tensor(self.ids[i : i + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.ids[i+1 : i + self.seq_len + 1], dtype=torch.long)
        return x, y

# ─────────────────────────────────────────────────────────────────────────────
# 2) Transformer LM 模型（单层示例，同前）
# ─────────────────────────────────────────────────────────────────────────────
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
        B,L,D = X.shape
        Xf    = X.permute(2,0,1).reshape(D, B*L)
        MX    = Matrix(Xf)
        Q = self.Wq(MX).data.reshape(D,B,L).permute(1,2,0)
        K = self.Wk(MX).data.reshape(D,B,L).permute(1,2,0)
        V = self.Wv(MX).data.reshape(D,B,L).permute(1,2,0)
        scores = (Q @ K.transpose(1,2)) / math.sqrt(D)
        A      = F.softmax(scores, dim=-1)
        Z      = A @ V
        Zf     = Z.permute(2,0,1).reshape(D, B*L)
        YO     = self.Wo(Matrix(Zf)).data
        return YO.reshape(D,B,L).permute(1,2,0)

class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model, dim_ff, max_len, num_layers=1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2)*-(math.log(10000.)/d_model))
        pe[:,0::2], pe[:,1::2] = torch.sin(pos*div), torch.cos(pos*div)
        self.pos_enc = pe.unsqueeze(0)
        self.self_attn = SingleHeadSelfAttention(d_model)
        self.norm1     = nn.LayerNorm(d_model)
        self.ffn       = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.ReLU(inplace=True),
            nn.Linear(dim_ff, d_model)
        )
        self.norm2     = nn.LayerNorm(d_model)
        self.fc_out    = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B,L = x.shape
        H   = self.embed(x) + self.pos_enc[:,:L,:].to(x.device)
        SA  = self.self_attn(H)
        H1  = self.norm1(H + SA)
        FF  = self.ffn(H1)
        H2  = self.norm2(H1 + FF)
        return self.fc_out(H2)

# ─────────────────────────────────────────────────────────────────────────────
# 3) 训练循环：每20 个 batch 打印一次 loss & 每 epoch 计算 perplexity
# ─────────────────────────────────────────────────────────────────────────────
def train_lm():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len    = 64
    batch_size = 128
    d_model    = 128
    dim_ff     = 256
    epochs     = 100
    lr         = 1e-3

    train_ds = PennTreebankLM(TRAIN_TOKENS, seq_len)
    loader   = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)

    model     = TransformerLM(len(vocab), d_model, dim_ff, max_len=seq_len).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for ep in range(1, epochs+1):
        model.train()
        total_loss = 0.0
        for idx, (xb, yb) in enumerate(loader, 1):
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)  # (B,L,V)
            loss   = criterion(logits.view(-1, logits.size(-1)), yb.view(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            if idx % 20 == 0:
                print(f"  Epoch {ep:02d} | Batch {idx:05d}/{len(loader):05d} | CE Loss {loss.item():.4f}")

        avg_loss = total_loss / len(loader)
        ppl      = math.exp(avg_loss)
        print(f"→ Epoch {ep:02d} | Avg CE Loss = {avg_loss:.4f} | Perplexity = {ppl:.2f}\n")

    # 绘制训练曲线
    plt.plot(range(1,epochs+1), [math.exp(total_loss/len(loader)) for _ in range(epochs)], marker='o')
    plt.xlabel("Epoch"); plt.ylabel("Perplexity"); plt.title("PTB Transformer LM")
    plt.show()

if __name__ == "__main__":
    train_lm()
