# ag_news_transformer_native.py

import os
import math
import re
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from collections import Counter

# ------------------------------------------------------------------------
# 1) 数据准备 (手动读取 CSV，无 torchtext)
# ------------------------------------------------------------------------
DATA_DIR  = os.path.join(os.path.dirname(__file__), "data", "ag_news_csv")
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
TEST_CSV  = os.path.join(DATA_DIR, "test.csv")

# 简单分词
_token_pattern = re.compile(r"\b\w+\b")
def tokenizer(text):
    return _token_pattern.findall(text.lower())

# 读取训练集，构建词表
train_df = pd.read_csv(TRAIN_CSV)

def yield_tokens():
    for _, row in train_df.iterrows():
        text = f"{row['Title']} {row['Description']}"
        for tok in tokenizer(text):
            yield tok

counter = Counter(yield_tokens())
# 只保留出现 >=2 次的词
vocab = {"<unk>":0, "<pad>":1}
for w, cnt in counter.items():
    if cnt >= 2:
        vocab[w] = len(vocab)
UNK_IDX = vocab["<unk>"]
PAD_IDX = vocab["<pad>"]

class AGNewsDataset(Dataset):
    def __init__(self, csv_path, max_len=64):
        df = pd.read_csv(csv_path)
        # “Class Index” 列值 1~4，减 1 得 0~3
        self.labels = torch.tensor(df["Class Index"].values.astype(int) - 1, dtype=torch.long)
        texts = (df["Title"] + " " + df["Description"]).tolist()
        self.max_len = max_len
        self.id_seqs = []
        for txt in texts:
            toks = tokenizer(txt)[:max_len]
            idxs = [vocab.get(t, UNK_IDX) for t in toks]
            if len(idxs) < max_len:
                idxs += [PAD_IDX] * (max_len - len(idxs))
            self.id_seqs.append(torch.tensor(idxs, dtype=torch.long))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.id_seqs[i], self.labels[i]

def collate_batch(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs), torch.stack(ys)

# ------------------------------------------------------------------------
# 2) 原生 Transformer 模型
# ------------------------------------------------------------------------
class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, dim_ff, num_layers, num_classes, max_len, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        # 位置编码
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pos_enc", pe.unsqueeze(0))  # (1,L,D)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="relu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.cls  = nn.Linear(d_model, num_classes)

    def forward(self, x):
        """
        x: (B, L) 长度 max_len 的 id 序列
        """
        B, L = x.size()
        # Embedding + 位置编码 → (B, L, D)
        h = self.embed(x) + self.pos_enc[:, :L, :]
        # Transformer 要求 (L, B, D)
        h = h.permute(1, 0, 2)
        h = self.transformer(h)
        # 回到 (B, D, L)
        h = h.permute(1, 2, 0)
        # 池化到 (B, D, 1) → (B, D)
        h = self.pool(h).squeeze(-1)
        # 分类
        return self.cls(h)

# ------------------------------------------------------------------------
# 3) 训练 & 评估
# ------------------------------------------------------------------------
def train_and_evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 超参
    max_len     = 64
    batch_size  = 128
    d_model     = 128
    nhead       = 4
    dim_ff      = 256
    num_layers  = 2
    num_classes = 4
    epochs      = 100
    lr          = 1e-3

    # 数据加载
    ds_tr = AGNewsDataset(TRAIN_CSV, max_len)
    ds_te = AGNewsDataset(TEST_CSV,  max_len)
    loader_tr = DataLoader(ds_tr, batch_size, shuffle=True,
                           collate_fn=collate_batch, num_workers=2)
    loader_te = DataLoader(ds_te, batch_size, shuffle=False,
                           collate_fn=collate_batch, num_workers=2)

    # 构建模型
    model = TransformerClassifier(
        vocab_size=len(vocab),
        d_model=d_model,
        nhead=nhead,
        dim_ff=dim_ff,
        num_layers=num_layers,
        num_classes=num_classes,
        max_len=max_len,
        dropout=0.1
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for ep in range(1, epochs+1):
        model.train()
        tot_loss = 0.0
        tot_corr = 0

        for idx, (xb, yb) in enumerate(loader_tr, start=1):
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)                 # (B, C)
            loss   = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            tot_loss += loss.item() * xb.size(0)
            tot_corr += (logits.argmax(dim=1) == yb).sum().item()

            if idx % 200 == 0:
                print(f"  Epoch {ep:02d}, batch {idx}/{len(loader_tr)}, loss={loss.item():.4f}")

        train_loss = tot_loss / len(ds_tr)
        train_acc  = tot_corr / len(ds_tr)

        # 验证
        model.eval()
        tot_corr = 0
        with torch.no_grad():
            for xb, yb in loader_te:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                tot_corr += (logits.argmax(dim=1) == yb).sum().item()
        test_acc = tot_corr / len(ds_te)

        print(f"Epoch {ep:02d} | Train Loss {train_loss:.4f} | "
              f"Train Acc {train_acc:.2%} | Test Acc {test_acc:.2%}")

if __name__ == "__main__":
    train_and_evaluate()
