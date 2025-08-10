# ag_news_transformer.py

import os
import math
import re
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from Matrix.Matrix import Matrix
import matplotlib.pyplot as plt
from collections import Counter

# -----------------------------------------------------------------------------
# 1) DATA LOADING (no torchtext)
# -----------------------------------------------------------------------------
DATA_DIR  = os.path.join(os.path.dirname(__file__), "data", "ag_news_csv")
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
TEST_CSV  = os.path.join(DATA_DIR, "test.csv")

# basic_english tokenizer
_token_pattern = re.compile(r"\b\w+\b")
def tokenizer(text):
    return _token_pattern.findall(text.lower())

# read with header, so pandas knows column names
train_df = pd.read_csv(TRAIN_CSV)  

# build vocab from training "Title" + "Description"
def yield_tokens():
    for _, row in train_df.iterrows():
        text = f"{row['Title']} {row['Description']}"
        for tok in tokenizer(text):
            yield tok

counter = Counter(yield_tokens())
vocab = {"<unk>":0, "<pad>":1}
for w, cnt in counter.items():
    if cnt >= 2:
        vocab[w] = len(vocab)
UNK_IDX = vocab["<unk>"]
PAD_IDX = vocab["<pad>"]

class AGNewsDataset(Dataset):
    def __init__(self, csv_path, max_len=64):
        df = pd.read_csv(csv_path)  # header row present
        # labels in column "Class Index", values 1–4
        self.labels = df["Class Index"].values.astype(int) - 1  # now 0..3
        texts = (df["Title"] + " " + df["Description"]).tolist()
        self.max_len = max_len
        self.id_seqs = []
        for txt in texts:
            toks = tokenizer(txt)[:max_len]
            idxs = [vocab.get(t, UNK_IDX) for t in toks]
            if len(idxs) < max_len:
                idxs += [PAD_IDX] * (max_len - len(idxs))
            self.id_seqs.append(idxs)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return torch.tensor(self.id_seqs[i], dtype=torch.long), self.labels[i]

def collate_batch(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long)

# -----------------------------------------------------------------------------
# 2) TRANSFORMER COMPONENTS
# -----------------------------------------------------------------------------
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
        B, L, D = X.shape
        Xf = X.permute(2,0,1).reshape(D, B*L)
        MX = Matrix(Xf)

        Q = self.Wq(MX).data.reshape(D, B, L).permute(1,2,0)
        K = self.Wk(MX).data.reshape(D, B, L).permute(1,2,0)
        V = self.Wv(MX).data.reshape(D, B, L).permute(1,2,0)

        scores = (Q @ K.transpose(1,2)) / math.sqrt(D)
        A = F.softmax(scores, dim=-1)
        Z = A @ V

        Zf = Z.permute(2,0,1).reshape(D, B*L)
        YO = self.Wo(Matrix(Zf)).data
        return YO.reshape(D, B, L).permute(1,2,0)

class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, dim_ff):
        super().__init__()
        self.self_attn = SingleHeadSelfAttention(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.ReLU(inplace=True),
            nn.Linear(dim_ff, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, X):
        SA = self.self_attn(X)
        X1 = self.norm1(X + SA)
        FF = self.ffn(X1)
        return self.norm2(X1 + FF)

class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, d_model, dim_ff, num_classes, max_len):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.pos_enc = pe.unsqueeze(0)
        self.encoder = TransformerEncoderBlock(d_model, dim_ff)
        self.pool    = nn.AdaptiveAvgPool1d(1)
        self.cls     = nn.Linear(d_model, num_classes)

    def forward(self, x):
        B, L = x.shape
        E = self.embed(x) + self.pos_enc[:,:L,:].to(x.device)
        H = self.encoder(E)
        H = H.permute(0,2,1)
        P = self.pool(H).squeeze(-1)
        return self.cls(P)

# -----------------------------------------------------------------------------
# 3) TRAIN & EVAL
# -----------------------------------------------------------------------------
def train_and_evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # hyper-params
    max_len     = 64
    batch_size  = 128
    d_model     = 128
    dim_ff      = 256
    num_classes = 4
    epochs      = 5
    lr          = 1e-3

    ds_tr = AGNewsDataset(TRAIN_CSV, max_len)
    ds_te = AGNewsDataset(TEST_CSV,  max_len)
    loader_tr = DataLoader(ds_tr, batch_size, shuffle=True,
                           collate_fn=collate_batch, num_workers=2)
    loader_te = DataLoader(ds_te, batch_size, shuffle=False,
                           collate_fn=collate_batch, num_workers=2)

    model = TransformerClassifier(len(vocab), d_model, dim_ff, num_classes, max_len)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for ep in range(1, epochs+1):
        model.train()
        tot_loss, tot_corr = 0.0, 0

        # <-- here we enumerate with a counter `idx` -->
        for idx, (xb, yb) in enumerate(loader_tr, start=1):
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss   = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            tot_loss += loss.item() * xb.size(0)
            tot_corr += (logits.argmax(1) == yb).sum().item()

            # <-- print every 200 batches -->
            if idx % 200 == 0:
                print(f"  Epoch {ep:02d}, batch {idx}/{len(loader_tr)}  loss={loss.item():.4f}")

        tr_loss = tot_loss / len(ds_tr)
        tr_acc  = tot_corr / len(ds_tr)

        model.eval()
        tot_corr = 0
        with torch.no_grad():
            for xb, yb in loader_te:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                tot_corr += (logits.argmax(1) == yb).sum().item()
        te_acc = tot_corr / len(ds_te)

        print(f"Epoch {ep:02d} | Train Loss {tr_loss:.4f} "
              f"| Train Acc {tr_acc:.2%} | Test Acc {te_acc:.2%}")


if __name__ == "__main__":
    train_and_evaluate()
