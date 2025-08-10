# wikitext2_lm_native.py

import os
import math
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# -------------------------------------------------------------------
# 1) 数据集与词表
# -------------------------------------------------------------------
DATA_ROOT    = os.path.join(os.path.dirname(__file__), "data", "wikitext-2")
TRAIN_TOKENS = os.path.join(DATA_ROOT, "wiki.train.tokens")

def tokenize(line):
    return line.strip().split()

# 先统计词频，保留出现 >=2 次的词
counter = Counter()
with open(TRAIN_TOKENS, encoding='utf-8') as f:
    for line in f:
        counter.update(tokenize(line.lower()))

vocab = {"<unk>":0, "<pad>":1}
for word, cnt in counter.items():
    if cnt >= 2:
        vocab[word] = len(vocab)
UNK_IDX = vocab["<unk>"]
PAD_IDX = vocab["<pad>"]

class WikiText2LM(Dataset):
    def __init__(self, path, seq_len=32):
        # 读取所有 token 并转 id
        tokens = []
        with open(path, encoding='utf-8') as f:
            for line in f:
                tokens.extend(tokenize(line.lower()))
        self.ids = [vocab.get(w, UNK_IDX) for w in tokens]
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
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model, dim_ff, max_len, nhead=8, nlayers=1, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        # 位置编码
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pos_enc", pe.unsqueeze(0))  # (1, L, D)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="relu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)

        # 输出层
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        """
        x: (B, L) 长度 seq_len 的 token id 序列
        returns logits: (B, L, V)
        """
        B, L = x.shape
        # Embedding + 位置编码 → (B, L, D)
        h = self.embed(x) + self.pos_enc[:, :L, :].to(x.device)
        # 转为 (L, B, D) 供 Transformer
        h = h.permute(1, 0, 2)
        h = self.transformer(h)
        # 回到 (B, L, D)
        h = h.permute(1, 0, 2)
        # 最后一层线性映射到 vocab 大小
        return self.fc_out(h)

# -------------------------------------------------------------------
# 3) 训练循环（每200 batch 打印一次平均损失）
# -------------------------------------------------------------------
def train_lm():
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len  = 64
    batch_sz = 128
    d_model  = 128
    dim_ff   = 256
    epochs   = 5
    lr       = 1e-3

    # 数据加载
    train_ds = WikiText2LM(TRAIN_TOKENS, seq_len=seq_len)
    loader   = DataLoader(train_ds, batch_size=batch_sz,
                          shuffle=True, num_workers=2, drop_last=True)

    # 模型、损失、优化
    model     = TransformerLM(
        vocab_size=len(vocab),
        d_model=d_model,
        dim_ff=dim_ff,
        max_len=seq_len,
        nhead=4,
        nlayers=1,
        dropout=0.1
    ).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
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
            if idx % 200 == 0:
                avg = running_loss / idx
                print(f"Epoch {ep:02d} | step {idx}/{len(loader)} | avg_loss={avg:.4f}")

        epoch_loss = running_loss / len(loader)
        all_losses.append(epoch_loss)
        print(f"→ End Epoch {ep:02d}: Avg Train Loss = {epoch_loss:.4f}\n")

    # 绘制训练损失曲线
    plt.figure(figsize=(6,4))
    plt.plot(all_losses, marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Avg Train Loss")
    plt.title("WikiText-2 Transformer LM")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    train_lm()
