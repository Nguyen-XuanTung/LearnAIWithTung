"""Lời giải bài tập NLP-06: Giải mã chuỗi nhãn BIO và tính Span-level F1."""

from __future__ import annotations


def bio_to_spans(tags: list[str]) -> set[tuple[int, int, str]]:
    """Giải mã chuỗi nhãn BIO thành tập các thực thể (start, end, entity_type).

    Quy ước CoNLL/seqeval:
    - 'B-X': đóng thực thể đang mở (nếu có) và mở thực thể mới loại X tại i.
    - 'I-X': nối tiếp nếu đang mở đúng loại X; nếu không (sau 'O' hoặc khác loại),
      đóng thực thể cũ (nếu có) và mở thực thể mới loại X tại i.
    - 'O': đóng thực thể đang mở (nếu có).
    """
    spans: set[tuple[int, int, str]] = set()
    active_start: int | None = None
    active_type: str | None = None

    for idx, tag in enumerate(tags):
        if not isinstance(tag, str):
            raise ValueError(f"Nhãn tại vị trí {idx} phải là chuỗi.")
        if tag == "O":
            if active_start is not None and active_type is not None:
                spans.add((active_start, idx - 1, active_type))
                active_start, active_type = None, None
        elif tag.startswith("B-") and len(tag) > 2:
            if active_start is not None and active_type is not None:
                spans.add((active_start, idx - 1, active_type))
            active_start = idx
            active_type = tag[2:]
        elif tag.startswith("I-") and len(tag) > 2:
            cur_type = tag[2:]
            if active_start is not None and active_type == cur_type:
                continue
            if active_start is not None and active_type is not None:
                spans.add((active_start, idx - 1, active_type))
            active_start = idx
            active_type = cur_type
        else:
            raise ValueError(f"Nhãn BIO không hợp lệ tại vị trí {idx}: '{tag}'.")

    if active_start is not None and active_type is not None:
        spans.add((active_start, len(tags) - 1, active_type))
    return spans


def span_f1_score(
    gold_batch: list[list[str]],
    pred_batch: list[list[str]],
) -> dict[str, float | int]:
    """Tính TP, FP, FN, Precision, Recall và F1 ở mức đoạn thực thể (exact span match)."""
    if len(gold_batch) != len(pred_batch):
        raise ValueError("Số lượng câu giữa gold_batch và pred_batch phải bằng nhau.")

    gold_spans: set[tuple[int, int, int, str]] = set()
    pred_spans: set[tuple[int, int, int, str]] = set()

    for sent_idx, (gold_seq, pred_seq) in enumerate(zip(gold_batch, pred_batch)):
        if len(gold_seq) != len(pred_seq):
            raise ValueError(
                f"Câu {sent_idx} có độ dài không khớp: gold={len(gold_seq)}, pred={len(pred_seq)}."
            )
        for start, end, ent_type in bio_to_spans(gold_seq):
            gold_spans.add((sent_idx, start, end, ent_type))
        for start, end, ent_type in bio_to_spans(pred_seq):
            pred_spans.add((sent_idx, start, end, ent_type))

    tp = len(gold_spans & pred_spans)
    fp = len(pred_spans - gold_spans)
    fn = len(gold_spans - pred_spans)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


if __name__ == "__main__":
    gold_sample = [
        ["B-PER", "O", "O", "B-ORG", "I-ORG", "O", "B-LOC"],
        ["B-PER", "B-PER", "O", "B-LOC", "I-LOC"],
    ]
    pred_sample = [
        ["B-PER", "O", "O", "B-ORG", "O", "O", "B-ORG"],
        ["B-PER", "I-PER", "O", "B-LOC", "I-LOC"],
    ]
    print("Gold spans[0]:", sorted(bio_to_spans(gold_sample[0])))
    print("Gold spans[1]:", sorted(bio_to_spans(gold_sample[1])))
    res = span_f1_score(gold_sample, pred_sample)
    print(
        f"tp={res['tp']}, fp={res['fp']}, fn={res['fn']}, "
        f"precision={res['precision']:.4f}, recall={res['recall']:.4f}, f1={res['f1']:.4f}"
    )
