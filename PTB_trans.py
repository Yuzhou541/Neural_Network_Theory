# ptb_lm_native.py

import os
import math
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────────────────────
# 1) 数据集与词表
# ─────────────────────────────────────────────────────────────────────────────
DATA_ROOT    = os.path.join(os.path.dirname(__file__), "data", "ptb")
TRAIN_TOKENS = os.path.join(DATA_ROOT, "ptb.train.txt")
VALID_TOKENS = os.path.join(DATA_ROOT, "ptb.valid.txt")
TEST_TOKENS  = os.path.join(DATA_ROOT, "ptb.test.txt")

def tokenize(line):
    return line.strip().lower().split()

# 构建词典（只保留出现 ≥2 次的词）
counter = Counter()
with open(TRAIN_TOKENS, encoding='utf-8') as f:
    for line in f:
        counter.update(tokenize(line))
vocab = {"<unk>": 0, "<pad>": 1}
for w, cnt in counter.items():
    if cnt >= 2:
        vocab[w] = len(vocab)
UNK_IDX, PAD_IDX = vocab["<unk>"], vocab["<pad>"]

class PennTreebankLM(Dataset):
    def __init__(self, path, seq_len=64):
        tokens = []
        with open(path, encoding='utf-8') as f:
            for line in f:
                tokens += tokenize(line)
        self.ids = [vocab.get(w, UNK_IDX) for w in tokens]
        self.seq_len = seq_len

    def __len__(self):
        return len(self.ids) - self.seq_len

    def __getitem__(self, i):
        x = torch.tensor(self.ids[i : i + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.ids[i+1 : i + self.seq_len + 1], dtype=torch.long)
        return x, y

# ─────────────────────────────────────────────────────────────────────────────
# 2) Transformer LM 模型（使用 nn.TransformerEncoder）
# ─────────────────────────────────────────────────────────────────────────────
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model, dim_ff, max_len,
                 nhead=4, nlayers=1, dropout=0.1):
        super().__init__()
        # token embedding + positional encoding
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) *
                             -(math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pos_enc", pe.unsqueeze(0))  # (1, L, D)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="relu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)

        # 输出层：将 d_model → vocab_size
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        """
        x: (B, L)  LongTensor of token IDs
        returns: logits (B, L, V)
        """
        B, L = x.size()
        # token embedding + positional encoding
        h = self.embed(x) + self.pos_enc[:, :L, :].to(x.device)  # (B, L, D)
        # 转为 (L, B, D) 输入 Transformer
        h = h.permute(1, 0, 2)
        h = self.transformer(h)
        # 回到 (B, L, D)
        h = h.permute(1, 0, 2)
        # 线性映射到词表大小
        return self.fc_out(h)

# ─────────────────────────────────────────────────────────────────────────────
# 3) 训练循环：每 20 个 batch 打印一次 loss，每个 epoch 计算 perplexity
# ─────────────────────────────────────────────────────────────────────────────
def train_lm():
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len   = 64
    batch_sz  = 128
    d_model   = 128
    dim_ff    = 256
    epochs    = 5
    lr        = 1e-3

    # 数据加载
    train_ds = PennTreebankLM(TRAIN_TOKENS, seq_len=seq_len)
    loader   = DataLoader(train_ds,
                          batch_size=batch_sz,
                          shuffle=True,
                          num_workers=2,
                          drop_last=True)

    # 模型 / 损失 / 优化器
    model     = TransformerLM(len(vocab), d_model, dim_ff, max_len=seq_len,
                              nhead=4, nlayers=1, dropout=0.1).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    perplexities = []

    for ep in range(1, epochs+1):
        model.train()
        total_loss = 0.0

        for idx, (xb, yb) in enumerate(loader, start=1):
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)  # (B, L, V)
            loss   = criterion(
                logits.view(-1, logits.size(-1)),
                yb.view(-1)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            if idx % 20 == 0:
                avg_loss = total_loss / idx
                print(f"  Epoch {ep:02d} | batch {idx:05d}/{len(loader):05d} "
                      f"| CE loss = {avg_loss:.4f}")

        avg_loss = total_loss / len(loader)
        ppl = math.exp(avg_loss)
        perplexities.append(ppl)
        print(f"→ Epoch {ep:02d} | Avg CE Loss = {avg_loss:.4f} | Perplexity = {ppl:.2f}\n")

    # 绘制 perplexity 曲线
    plt.figure(figsize=(6,4))
    plt.plot(range(1, epochs+1), perplexities, marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Perplexity")
    plt.title("PTB Transformer LM Perplexity")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    train_lm()
