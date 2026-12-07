"""Lời giải đầy đủ cho bài tập NLP-10: BERT và Transformer cho NLP ứng dụng."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

LOCAL_CSV = Path("datasets/product_reviews_vi.csv")
RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"


def build_attention_mask(seq_len: int, is_causal: bool, pad_mask: torch.Tensor) -> torch.Tensor:
    bsz = pad_mask.shape[0]
    mask = pad_mask.unsqueeze(1).unsqueeze(2).expand(bsz, 1, seq_len, seq_len).clone()
    if is_causal:
        causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=pad_mask.device), diagonal=1)
        mask = mask | causal.unsqueeze(0).unsqueeze(0)
    out = torch.zeros((bsz, 1, seq_len, seq_len), dtype=torch.float32, device=pad_mask.device)
    return out.masked_fill(mask, float("-inf"))


class TransformerSequenceClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 2,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        max_len: int = 24,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        key_padding_mask = input_ids == self.pad_id
        hidden = self.norm(self.encoder(x, src_key_padding_mask=key_padding_mask))
        valid = (~key_padding_mask).unsqueeze(-1).float()
        pooled = (hidden * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return self.classifier(pooled)


def encode_texts(texts: list[str], word2id: dict[str, int], max_len: int = 20) -> torch.Tensor:
    mat = np.zeros((len(texts), max_len), dtype=np.int64)
    cls_id, sep_id, unk_id = word2id["[CLS]"], word2id["[SEP]"], word2id["[UNK]"]
    for i, t in enumerate(texts):
        toks = [w.strip(".,!?") for w in t.lower().split() if w.strip(".,!?")]
        seq = [cls_id] + [word2id.get(w, unk_id) for w in toks[: max_len - 2]] + [sep_id]
        mat[i, : len(seq)] = seq
    return torch.from_numpy(mat)


def main() -> None:
    torch.manual_seed(42)
    qkv = torch.tensor([[[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 2.0, 2.0, 0.0], [5.0, 5.0, 5.0, 5.0]]])
    pad_m = torch.tensor([[False, False, False, True]])
    sc = (qkv @ qkv.transpose(-2, -1)) / math.sqrt(4.0)
    w_bert = torch.softmax(sc + build_attention_mask(4, False, pad_m).squeeze(1), dim=-1)
    w_gpt = torch.softmax(sc + build_attention_mask(4, True, pad_m).squeeze(1), dim=-1)
    assert float(w_bert[0, 1, 2]) > 0.0 and float(w_bert[0, 1, 3]) == 0.0
    assert float(w_gpt[0, 1, 2]) == 0.0 and float(w_gpt[0, 1, 3]) == 0.0
    print("Ex1 BERT[t=1]:", np.round(w_bert[0, 1].numpy(), 4).tolist(), "| GPT[t=1]:", np.round(w_gpt[0, 1].numpy(), 4).tolist())

    # Bài 2, 3, 4: Huấn luyện TransformerEncoder trên product_reviews_vi.csv
    df = pd.read_csv(LOCAL_CSV if LOCAL_CSV.exists() else RAW_URL)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_idx, te_idx = next(splitter.split(df, df["sentiment"], groups=df["text"]))
    tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]

    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for t in tr_df["text"]:
        for w in [x.strip(".,!?") for x in t.lower().split() if x.strip(".,!?")]:
            if w not in vocab:
                vocab[w] = len(vocab)

    X_tr = encode_texts(tr_df["text"].tolist(), vocab, max_len=20)
    X_te = encode_texts(te_df["text"].tolist(), vocab, max_len=20)
    y_tr = torch.tensor(tr_df["sentiment"].to_numpy(), dtype=torch.long)
    y_te = te_df["sentiment"].to_numpy()

    model = TransformerSequenceClassifier(len(vocab), max_len=24)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(35):
        model.train()
        opt.zero_grad()
        logits = model(X_tr)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        te_logits = model(X_te)
        assert torch.isfinite(te_logits).all()
        preds = te_logits.argmax(dim=-1).numpy()
    print(f"Ex2-4 Loss={float(loss.item()):.4f} | Test Acc={accuracy_score(y_te, preds):.4f} | Test Macro-F1={f1_score(y_te, preds, average='macro'):.4f}")

    # Bài 5: Kiểm tra bất biến khi thay đổi số [PAD]
    seq8 = torch.tensor([[2, 5, 7, 3, 0, 0, 0, 0]])
    seq14 = torch.tensor([[2, 5, 7, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
    with torch.no_grad():
        pad_diff = float((model(seq8) - model(seq14)).abs().max().item())
    assert pad_diff < 1e-5
    print(f"Ex5 pad invariance max_diff={pad_diff:.2e}")


if __name__ == "__main__":
    main()
