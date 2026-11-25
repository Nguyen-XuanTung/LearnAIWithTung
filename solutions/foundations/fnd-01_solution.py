"""Lời giải bài tập FND-01: Min-Max scaling bằng Python thuần."""

from __future__ import annotations


def min_max_scale(values: list[float]) -> list[float]:
    """Đưa danh sách số thực về đoạn [0, 1] an toàn khi các phần tử bằng nhau."""
    if not values:
        raise ValueError("Danh sách đầu vào không được rỗng.")
    v_min = min(values)
    v_max = max(values)
    span = v_max - v_min
    if span == 0.0:
        return [0.0 for _ in values]
    return [round((x - v_min) / span, 6) for x in values]


if __name__ == "__main__":
    sample = [10.0, 20.0, 30.0, 50.0]
    print("Input:", sample)
    print("Scaled:", min_max_scale(sample))
