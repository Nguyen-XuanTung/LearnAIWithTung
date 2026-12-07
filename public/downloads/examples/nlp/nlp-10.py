"""NLP-10: BERT và Transformer cho NLP ứng dụng (PyTorch TransformerEncoder + HuggingFace API)."""

from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "product_reviews_vi.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


# === SNIPPET: attention_masks | So sánh mặt nạ hai chiều (BERT Encoder) và nhân quả (GPT Decoder) ===
def build_attention_mask(seq_len: int, is_causal: bool, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Tạo additive mask (N, 1, T, T): 0.0 hợp lệ, -inf bị che ([PAD] hoặc tương lai j > i)."""
    bsz = pad_mask.shape[0] if pad_mask is not None else 1
    device = pad_mask.device if pad_mask is not None else torch.device("cpu")
    mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=torch.float32, device=device)
    if is_causal:
        future = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)
        mask = mask.masked_fill(future.unsqueeze(0).unsqueeze(0), float("-inf"))
    if pad_mask is not None:
        mask = mask.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
    return mask


# === SNIPPET: transformer_classifier | Bộ phân loại PyTorch TransformerEncoder mô phỏng BERT Classifier ===
class TransformerSequenceClassifier(nn.Module):
    """Kiến trúc Encoder-only: Token+Pos Embedding -> nn.TransformerEncoder -> Masked Mean Pool -> Classifier."""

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
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.token_emb(input_ids) + self.pos_emb(pos_ids)
        # Quy ước PyTorch TransformerEncoder: True nghĩa là vị trí BỊ CHE ([PAD])
        key_padding_mask = input_ids == self.pad_id
        hidden = self.encoder(x, src_key_padding_mask=key_padding_mask)
        hidden = self.norm(hidden)
        valid_mask = (~key_padding_mask).unsqueeze(-1).float()
        pooled = (hidden * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1.0)
        return self.classifier(pooled)


def encode_texts_for_transformer(
    texts: list[str],
    word2id: dict[str, int],
    max_len: int = 20,
) -> torch.Tensor:
    """Đóng gói [CLS] + tokens + [SEP] và đệm [PAD] = 0."""
    cls_id, sep_id, unk_id, pad_id = word2id["[CLS]"], word2id["[SEP]"], word2id["[UNK]"], word2id["[PAD]"]
    mat = np.full((len(texts), max_len), pad_id, dtype=np.int64)
    for row_idx, text in enumerate(texts):
        toks = [t.strip(".,!?") for t in text.lower().split() if t.strip(".,!?")]
        seq = [cls_id] + [word2id.get(t, unk_id) for t in toks[: max_len - 2]] + [sep_id]
        mat[row_idx, : len(seq)] = np.asarray(seq, dtype=np.int64)
    return torch.from_numpy(mat)


def main() -> None:
    set_seed(SEED)
    print("=== 1. Kiểm chứng mặt nạ BERT (2 chiều) vs GPT (Causal) ===")
    qkv = torch.tensor(
        [[[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 2.0, 2.0, 0.0], [5.0, 5.0, 5.0, 5.0]]],
        dtype=torch.float32,
    )
    pad_mask = torch.tensor([[False, False, False, True]])
    scores = torch.matmul(qkv, qkv.transpose(-2, -1)) / math.sqrt(4.0)
    w_bert = torch.softmax(scores + build_attention_mask(4, False, pad_mask).squeeze(1), dim=-1)
    w_gpt = torch.softmax(scores + build_attention_mask(4, True, pad_mask).squeeze(1), dim=-1)
    print("BERT weights[t=1] (nhìn 2 chiều, che [PAD]):", np.round(w_bert[0, 1].numpy(), 4).tolist())
    print("GPT  weights[t=1] (causal, che tương lai)  :", np.round(w_gpt[0, 1].numpy(), 4).tolist())

    print("\n=== 2. Huấn luyện PyTorch TransformerEncoderClassifier trên product_reviews_vi.csv ===")
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr_idx, te_idx = next(splitter.split(df, df["sentiment"], groups=df["text"]))
    train_df = df.iloc[tr_idx].reset_index(drop=True)
    test_df = df.iloc[te_idx].reset_index(drop=True)

    word2id = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for text in train_df["text"]:
        for tok in [t.strip(".,!?") for t in text.lower().split() if t.strip(".,!?")]:
            if tok not in word2id:
                word2id[tok] = len(word2id)

    X_tr = encode_texts_for_transformer(train_df["text"].tolist(), word2id, max_len=20)
    X_te = encode_texts_for_transformer(test_df["text"].tolist(), word2id, max_len=20)
    y_tr = torch.tensor(train_df["sentiment"].to_numpy(), dtype=torch.long)
    y_te_np = test_df["sentiment"].to_numpy()

    model = TransformerSequenceClassifier(vocab_size=len(word2id), num_classes=2, d_model=32, nhead=4, num_layers=2, max_len=20)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    losses: list[float] = []
    for _ in range(35):
        model.train()
        optimizer.zero_grad()
        logits = model(X_tr)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))

    model.eval()
    with torch.no_grad():
        te_logits = model(X_te)
        te_probs = F.softmax(te_logits, dim=-1).numpy()
        te_preds = te_logits.argmax(dim=-1).numpy()

    print(f"Vocab (fit train only): {len(word2id)} | Loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"Test Accuracy = {accuracy_score(y_te_np, te_preds):.4f} | Test Macro-F1 = {f1_score(y_te_np, te_preds, average='macro'):.4f}")
    print(f"Sample logits[0]={np.round(te_logits[0].numpy(), 4).tolist()} -> probs={np.round(te_probs[0], 4).tolist()} (gold={y_te_np[0]})")

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(losses, color="#2563eb")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Huấn luyện PyTorch TransformerEncoderClassifier")
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
