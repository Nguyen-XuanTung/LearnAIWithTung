"""Lời giải bài tập NLP-07: Tạo batch có mặt nạ đệm, Masked Cross-Entropy và Beam Search cho Seq2Seq."""

from __future__ import annotations

from typing import Callable

import numpy as np


def build_seq2seq_batch_masks(
    tgt_seqs: list[list[int]],
    bos_id: int = 1,
    eos_id: int = 2,
    pad_id: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo bộ tensor đầu vào decoder, nhãn đích và mặt nạ padding cho Seq2Seq.

    Trả về:
        tgt_in: mảng int64 kích thước (N, T_y) bắt đầu bằng bos_id
        tgt_out: mảng int64 kích thước (N, T_y) kết thúc bằng eos_id
        mask: mảng float64 kích thước (N, T_y) bằng 1.0 tại token thật và 0.0 tại pad_id
    """
    if not tgt_seqs:
        raise ValueError("tgt_seqs không được rỗng.")
    if len({bos_id, eos_id, pad_id}) < 3:
        raise ValueError("bos_id, eos_id và pad_id phải là ba chỉ số khác nhau.")

    n = len(tgt_seqs)
    max_len = max(len(seq) for seq in tgt_seqs) + 1
    tgt_in = np.full((n, max_len), pad_id, dtype=np.int64)
    tgt_out = np.full((n, max_len), pad_id, dtype=np.int64)

    for i, seq in enumerate(tgt_seqs):
        for tok in seq:
            if tok in (bos_id, eos_id, pad_id):
                raise ValueError(f"Chuỗi đích chứa token đặc biệt không hợp lệ ở nội dung: {tok}")
        in_row = [bos_id] + list(seq)
        out_row = list(seq) + [eos_id]
        tgt_in[i, : len(in_row)] = np.asarray(in_row, dtype=np.int64)
        tgt_out[i, : len(out_row)] = np.asarray(out_row, dtype=np.int64)

    mask = (tgt_out != pad_id).astype(np.float64)
    return tgt_in, tgt_out, mask


def masked_seq_cross_entropy(
    logits: np.ndarray,
    tgt_out: np.ndarray,
    pad_id: int = 0,
) -> float:
    """Tính Masked Cross-Entropy trung bình trên các token khác pad_id bằng NumPy ổn định số học."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    targets_arr = np.asarray(tgt_out, dtype=np.int64)

    if logits_arr.ndim != 3:
        raise ValueError("logits phải là mảng 3 chiều (N, T_y, V).")
    if targets_arr.shape != logits_arr.shape[:2]:
        raise ValueError("Kích thước tgt_out phải khớp với hai trục đầu của logits.")

    mask = (targets_arr != pad_id).astype(np.float64)
    valid_count = float(mask.sum())
    if valid_count <= 0.0:
        raise ValueError("Không có token hợp lệ nào khác pad_id để tính mất mát.")

    max_logits = np.max(logits_arr, axis=-1, keepdims=True)
    shifted = logits_arr - max_logits
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_probs = shifted - log_sum_exp

    n_idx = np.arange(targets_arr.shape[0])[:, None]
    t_idx = np.arange(targets_arr.shape[1])[None, :]
    target_log_probs = log_probs[n_idx, t_idx, targets_arr]

    loss = -np.sum(target_log_probs * mask) / valid_count
    return float(loss)


def beam_search_decode(
    step_fn: Callable[[int, object], tuple[np.ndarray, object]],
    init_state: object,
    bos_id: int = 1,
    eos_id: int = 2,
    pad_id: int = 0,
    max_len: int = 12,
    beam_width: int = 2,
    alpha: float = 0.6,
) -> tuple[list[int], float]:
    """Giải mã Beam Search cho một chuỗi với chuẩn hóa độ dài score / max(1, len)^alpha."""
    if beam_width < 1 or max_len < 1:
        raise ValueError("beam_width và max_len phải >= 1.")

    beams: list[tuple[float, list[int], object, bool]] = [(0.0, [], init_state, False)]

    for _ in range(max_len):
        candidates: list[tuple[float, list[int], object, bool]] = []
        all_ended = True
        for score, seq, state, ended in beams:
            if ended:
                candidates.append((score, seq, state, True))
                continue
            all_ended = False
            last_tok = seq[-1] if seq else bos_id
            logits, next_state = step_fn(last_tok, state)
            logits_arr = np.asarray(logits, dtype=np.float64)
            shifted = logits_arr - np.max(logits_arr)
            log_probs = shifted - np.log(np.sum(np.exp(shifted)))

            top_indices = np.argsort(log_probs)[::-1]
            added = 0
            for idx in top_indices:
                tok_id = int(idx)
                if tok_id == pad_id:
                    continue
                new_score = score + float(log_probs[tok_id])
                if tok_id == eos_id:
                    candidates.append((new_score, seq, next_state, True))
                else:
                    candidates.append((new_score, seq + [tok_id], next_state, False))
                added += 1
                if added >= beam_width:
                    break
        if all_ended or not candidates:
            break
        candidates.sort(key=lambda item: item[0] / (max(1, len(item[1])) ** alpha), reverse=True)
        beams = candidates[:beam_width]
        if all(b[3] for b in beams):
            break

    best = max(beams, key=lambda item: item[0] / (max(1, len(item[1])) ** alpha))
    norm_score = best[0] / (max(1, len(best[1])) ** alpha)
    return best[1], float(norm_score)


def fix_seq2seq_padding_bugs(seed: int = 42) -> dict[str, float]:
    """Khắc phục trôi trạng thái ẩn bằng pack_padded_sequence và Masked CE với ignore_index=0."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils.rnn import pack_padded_sequence

    torch.manual_seed(seed)
    emb = nn.Embedding(10, 4, padding_idx=0)
    gru = nn.GRU(4, 6, batch_first=True)
    x_clean = torch.tensor([[4, 5]], dtype=torch.long)
    x_padded = torch.tensor([[4, 5, 0, 0, 0]], dtype=torch.long)
    lens = torch.tensor([2], dtype=torch.long)
    with torch.no_grad():
        _, h_clean = gru(emb(x_clean))
        _, h_naive = gru(emb(x_padded))
        _, h_packed = gru(pack_padded_sequence(emb(x_padded), lens, batch_first=True, enforce_sorted=False))
    targets = torch.tensor([[3, 2, 0], [3, 3, 2]], dtype=torch.long)
    logits = torch.tensor(
        [
            [[0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 1.5, 0.0], [4.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 2.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    unmasked_ce = float(F.cross_entropy(logits.reshape(-1, 4), targets.reshape(-1)).item())
    masked_ce = float(F.cross_entropy(logits.reshape(-1, 4), targets.reshape(-1), ignore_index=0).item())
    return {
        "drift_without_pack": round(float((h_clean - h_naive).abs().max().item()), 6),
        "drift_with_pack": round(float((h_clean - h_packed).abs().max().item()), 6),
        "unmasked_ce": round(unmasked_ce, 6),
        "masked_ce": round(masked_ce, 6),
    }


if __name__ == "__main__":
    tgt_in, tgt_out, mask = build_seq2seq_batch_masks([[3, 4], [5]], bos_id=1, eos_id=2, pad_id=0)
    print("tgt_in:\n", tgt_in)
    print("tgt_out:\n", tgt_out)
    print("mask:\n", mask)

    sample_logits = np.array(
        [
            [[0.0, 0.0, 0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 1.5, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 1.5, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    loss = masked_seq_cross_entropy(sample_logits, tgt_out, pad_id=0)
    print(f"masked_ce={loss:.4f}")

    # Đồ thị bước giải mã giả lập nơi Greedy chọn tok 3 ở bước 0 (tổng điểm thấp hơn), còn Beam Search tìm ra tok 4 -> 5 -> <eos>
    transition = {
        (1, 0): np.array([-10.0, -10.0, -10.0, -0.5, -0.7, -5.0]),
        (3, 1): np.array([-10.0, -10.0, -2.5, -3.0, -3.0, -3.0]),
        (4, 1): np.array([-10.0, -10.0, -5.0, -5.0, -5.0, -0.1]),
        (5, 2): np.array([-10.0, -10.0, -0.1, -5.0, -5.0, -5.0]),
    }

    def toy_step(tok: int, step: int) -> tuple[np.ndarray, int]:
        default_logits = np.array([-10.0, -10.0, -0.2, -5.0, -5.0, -5.0])
        return transition.get((tok, step), default_logits), step + 1

    best_seq, best_score = beam_search_decode(toy_step, init_state=0, beam_width=2, max_len=5, alpha=0.6)
    print(f"beam_seq={best_seq}, norm_score={best_score:.4f}")
