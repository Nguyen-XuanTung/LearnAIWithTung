"""NLP-10: BERT và Transformer cho NLP ứng dụng (PyTorch TransformerEncoder + HuggingFace API)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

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


def mask_demo() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trọng số chú ý của 4 vị trí (vị trí cuối là [PAD]): mặt nạ hai chiều, nhân quả, và không che gì."""
    qkv = torch.tensor(
        [[[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 2.0, 2.0, 0.0], [5.0, 5.0, 5.0, 5.0]]],
        dtype=torch.float32,
    )
    pad_mask = torch.tensor([[False, False, False, True]])
    scores = torch.matmul(qkv, qkv.transpose(-2, -1)) / math.sqrt(4.0)
    w_bert = torch.softmax(scores + build_attention_mask(4, False, pad_mask).squeeze(1), dim=-1)
    w_gpt = torch.softmax(scores + build_attention_mask(4, True, pad_mask).squeeze(1), dim=-1)
    w_none = torch.softmax(scores, dim=-1)
    return w_bert[0].numpy(), w_gpt[0].numpy(), w_none[0].numpy()


def reversed_mask_demo() -> tuple[list[bool], list[bool]]:
    """Đưa mặt nạ kiểu Hugging Face (True ở token thật) vào src_key_padding_mask: hàng nào ra nan?"""
    set_seed(SEED)
    model = TransformerSequenceClassifier(vocab_size=10, max_len=8).eval()
    ids = torch.tensor([[2, 4, 5, 3, 0, 0], [2, 4, 5, 6, 7, 3]])
    pos = torch.arange(ids.shape[1]).unsqueeze(0).expand_as(ids)
    x = model.token_emb(ids) + model.pos_emb(pos)
    with torch.no_grad():
        right = model.encoder(x, src_key_padding_mask=ids == 0)
        wrong = model.encoder(x, src_key_padding_mask=ids != 0)
    return [bool(torch.isnan(r).any()) for r in right], [bool(torch.isnan(r).any()) for r in wrong]


# === SNIPPET: leave_one_out | Học từ đầu, chấm bằng leave-one-out trên các câu khác nhau ===
def tokenize(text: str) -> list[str]:
    return [t.strip(".,!?") for t in text.lower().split() if t.strip(".,!?")]


def load_unique_reviews() -> pd.DataFrame:
    """Đọc product_reviews_vi.csv và giữ mỗi câu một lần, vì nhiều dòng lặp lại cùng một câu."""
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    return pd.read_csv(source).drop_duplicates("text").reset_index(drop=True)


def train_from_scratch(texts: list[str], labels: np.ndarray, epochs: int = 35) -> tuple[nn.Module, dict, list[float]]:
    """Từ điển học trên câu học, Transformer khởi tạo ngẫu nhiên, học cả lô trong 35 lượt."""
    word2id = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for text in texts:
        for tok in tokenize(text):
            word2id.setdefault(tok, len(word2id))
    x = encode_texts_for_transformer(texts, word2id, max_len=20)
    y = torch.tensor(labels, dtype=torch.long)
    set_seed(SEED)
    model = TransformerSequenceClassifier(vocab_size=len(word2id), num_classes=2, d_model=32, nhead=4,
                                          num_layers=2, max_len=20)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    losses: list[float] = []
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))
    model.eval()
    return model, word2id, losses


def leave_one_out(df: pd.DataFrame) -> dict[str, object]:
    """Mỗi lần bỏ ra một câu, học trên các câu còn lại, đoán câu bỏ ra."""
    hits, train_all_right = [], 0
    first_losses: list[float] = []
    n_params = 0
    for i in range(len(df)):
        train = df.drop(index=i)
        model, word2id, losses = train_from_scratch(train["text"].tolist(), train["sentiment"].to_numpy())
        if i == 0:
            first_losses = losses
            n_params = sum(p.numel() for p in model.parameters())
        with torch.no_grad():
            x_tr = encode_texts_for_transformer(train["text"].tolist(), word2id, max_len=20)
            train_pred = model(x_tr).argmax(dim=-1).numpy()
            x_te = encode_texts_for_transformer([df.loc[i, "text"]], word2id, max_len=20)
            pred = int(model(x_te).argmax(dim=-1).item())
        train_all_right += int((train_pred == train["sentiment"].to_numpy()).all())
        hits.append(pred == int(df.loc[i, "sentiment"]))
    return {"hits": hits, "train_all_right": train_all_right, "losses": first_losses, "n_params": n_params}


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    set_seed(SEED)
    w_bert, w_gpt, w_none = mask_demo()
    print("=== 1. Trọng số chú ý của vị trí 2 ===")
    print("BERT: " + " ".join(f"{v:.3f}" for v in w_bert[1]))
    print("GPT:  " + " ".join(f"{v:.3f}" for v in w_gpt[1]))
    print("Quên che [PAD]: " + " ".join(f"{v:.3f}" for v in w_none[1]))
    ok, bad = reversed_mask_demo()
    print("Mặt nạ đúng, ra nan:  " + " ".join(str(v) for v in ok))
    print("Mặt nạ ngược, ra nan: " + " ".join(str(v) for v in bad))

    df = load_unique_reviews()
    n_pos = int(df["sentiment"].sum())
    print(f"\n=== 2. {len(df)} câu khác nhau: {n_pos} khen, {len(df) - n_pos} chê ===")

    r = leave_one_out(df)
    n = len(df)
    print("\n=== 3. Leave-one-out, Transformer học từ đầu ===")
    print(f"Tham số: {r['n_params']:,}".replace(",", ".") + f", câu học mỗi lần: {n - 1}")
    print(f"Loss lần học đầu: {r['losses'][0]:.2f} -> {r['losses'][-1]:.2f}")
    print(f"Đúng hết câu học: {r['train_all_right']}/{n} lần")
    print(f"Luôn đoán khen:   {max(n_pos, n - n_pos)}/{n}")
    print(f"Transformer:      {sum(r['hits'])}/{n}")


if __name__ == "__main__":
    main()
