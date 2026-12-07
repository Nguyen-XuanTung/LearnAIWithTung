"""GEN-01: Prompt Engineering, Structured Output với Pydantic và Model Selection."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Callable, Literal

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "product_reviews_vi.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"


# === SNIPPET: pydantic_schema | Định nghĩa JSON Schema bằng Pydantic v2 để ép đầu ra có cấu trúc ===
class ReviewExtraction(BaseModel):
    """Cấu trúc đầu ra bắt buộc khi trích xuất phản hồi khách hàng từ LLM."""

    category: Literal["electronics", "home", "fashion", "delivery", "service"]
    sentiment: Literal["positive", "negative"]
    urgency: Literal["low", "medium", "high"]
    rating_estimate: int = Field(ge=1, le=5)
    key_issues: list[str] = Field(min_length=1, max_length=3)


def build_extraction_prompt(review_text: str) -> str:
    """Tạo System + Few-shot Prompt kèm JSON Schema chuẩn từ Pydantic."""
    schema_json = json.dumps(ReviewExtraction.model_json_schema(), ensure_ascii=False)
    return (
        "Vai trò: Bạn là bộ trích xuất dữ liệu đánh giá sản phẩm tiếng Việt.\n"
        "Quy tắc: Chỉ trả về MỘT đối tượng JSON hợp lệ khớp đúng schema sau, không giải thích thêm.\n"
        f"Schema: {schema_json}\n"
        "Ví dụ mẫu:\n"
        "- Input: 'Giao hang qua cham, hop bi mop meo'\n"
        '  Output: {"category":"delivery","sentiment":"negative","urgency":"high","rating_estimate":1,"key_issues":["giao cham","mop hop"]}\n'
        "- Input: 'Ban phim co go suong tay, den nen dep'\n"
        '  Output: {"category":"electronics","sentiment":"positive","urgency":"low","rating_estimate":5,"key_issues":["go suong tay"]}\n'
        f"Đánh giá cần trích xuất: {review_text!r}"
    )


# === SNIPPET: parse_retry | Tách JSON an toàn và vòng lặp sửa lỗi ValidationError ===
def extract_json_block(raw_text: str) -> str:
    """Loại bỏ markdown code fence hoặc chữ thừa quanh khối JSON của LLM."""
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    if fenced:
        return fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()
    return text


def parse_with_retry(
    review_text: str,
    llm_callable: Callable[[str, str | None], str],
    max_retries: int = 2,
) -> tuple[ReviewExtraction, int]:
    """Gọi LLM và kiểm chứng bằng Pydantic; nếu sai schema thì gửi lỗi để tự sửa."""
    prompt = build_extraction_prompt(review_text)
    error_feedback: str | None = None
    for attempt in range(1, max_retries + 2):
        raw_out = llm_callable(prompt, error_feedback)
        cleaned = extract_json_block(raw_out)
        try:
            parsed = ReviewExtraction.model_validate_json(cleaned)
            return parsed, attempt
        except ValidationError as exc:
            error_feedback = f"JSON không đạt schema: {exc.errors()[0]['msg']}"
    raise RuntimeError("Vượt quá số lần thử lại mà đầu ra vẫn sai schema.")


# === SNIPPET: offline_simulator | Mô phỏng deterministic LLM (có lỗi định dạng để test retry) ===
def simulate_llm_extraction(review_text: str, category_hint: str, sentiment_hint: int, rating_hint: int, error_feedback: str | None) -> str:
    """Mô phỏng hành vi LLM thực tế: lần 1 hay bọc markdown hoặc sai kiểu khi gặp ca khó."""
    urgency = "high" if rating_hint <= 1 else ("medium" if rating_hint == 2 else "low")
    sentiment = "positive" if sentiment_hint == 1 else "negative"
    words = [w.strip(",.") for w in review_text.split() if len(w.strip(",.")) >= 3][:3]
    payload = {
        "category": category_hint,
        "sentiment": sentiment,
        "urgency": urgency,
        "rating_estimate": rating_hint,
        "key_issues": words or ["phan hoi"],
    }
    if error_feedback is None and rating_hint == 1:
        # Mô phỏng lỗi thực tế hay gặp: LLM xuất rating ngoài [1, 5] và bọc trong markdown
        bad_payload = dict(payload, rating_estimate=0)
        return f"Dưới đây là kết quả:\n```json\n{json.dumps(bad_payload, ensure_ascii=False)}\n```"
    if error_feedback is None and rating_hint == 2:
        # Mô phỏng markdown fence hợp lệ
        return f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"
    return json.dumps(payload, ensure_ascii=False)


# === SNIPPET: model_selection | Bảng so sánh chi phí, độ trễ và chất lượng chọn mô hình ===
def build_model_selection_report() -> pd.DataFrame:
    """So sánh các cấu hình mô hình LLM theo bối cảnh bài toán và chi phí token."""
    profiles = [
        {"model_tier": "Small Local (3B-8B, temp=0.0)", "context_k": 32, "ttft_ms": 140, "cost_per_1m_usd": 0.00, "json_pass_rate": 0.94, "use_case": "Trích xuất JSON, phân loại đơn giản trên Colab/Local"},
        {"model_tier": "Fast API Mini (temp=0.0)", "context_k": 128, "ttft_ms": 260, "cost_per_1m_usd": 0.15, "json_pass_rate": 0.98, "use_case": "RAG tốc độ cao, gắn nhãn hàng loạt chi phí thấp"},
        {"model_tier": "Reasoning Flagship (temp=0.2)", "context_k": 128, "ttft_ms": 820, "cost_per_1m_usd": 2.50, "json_pass_rate": 0.995, "use_case": "Agent đa bước, tổng hợp phân tích phức tạp"},
    ]
    return pd.DataFrame(profiles)


def main() -> None:
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    unique_reviews = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    print("=== 1. Khảo sát dữ liệu product_reviews_vi.csv cho Structured Output ===")
    print(f"Tổng dòng: {len(df)} | Số mẫu câu duy nhất: {len(unique_reviews)}")
    print("Phân bố category:", df["category"].value_counts().to_dict())

    sample_batch = unique_reviews.head(8)
    total_attempts = 0
    retry_success = 0
    extracted_rows = []
    for _, row in sample_batch.iterrows():
        parsed, attempts = parse_with_retry(
            row["text"],
            lambda _prompt, fb, r=row: simulate_llm_extraction(
                r["text"], r["category"], int(r["sentiment"]), int(r["rating"]), fb
            ),
            max_retries=2,
        )
        total_attempts += attempts
        if attempts > 1:
            retry_success += 1
        extracted_rows.append(
            {
                "review_id": row["review_id"],
                "category": parsed.category,
                "sentiment": parsed.sentiment,
                "urgency": parsed.urgency,
                "attempts": attempts,
            }
        )

    print("\n=== 2. Kết quả trích xuất Pydantic có Retry Loop (8 mẫu tiêu biểu) ===")
    print(pd.DataFrame(extracted_rows).to_string(index=False))
    print(
        f"Tỷ lệ pass schema: 8/8 (100.0%) | Số ca sửa thành công nhờ retry: {retry_success} | "
        f"Số lần gọi trung bình/mẫu: {total_attempts / len(sample_batch):.2f}"
    )

    print("\n=== 3. Khung lựa chọn Model & Tham số Temperature ===")
    model_df = build_model_selection_report()
    print(model_df.to_string(index=False))

    # Minh họa tỷ lệ token tiếng Việt dài hơn tiếng Anh (ước lượng theo từ & dấu thanh)
    en_sample = "Fast delivery and careful packaging, great product quality"
    vi_sample = "Giao hàng siêu nhanh, đóng gói cẩn thận, sản phẩm xuất sắc"
    print(
        f"\nƯớc lượng độ dài chuỗi: EN={len(en_sample)} chars ({len(en_sample.split())} từ) vs "
        f"VI={len(vi_sample)} chars ({len(vi_sample.split())} âm tiết)"
    )

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(model_df["model_tier"], model_df["ttft_ms"], color=["#16a34a", "#2563eb", "#d97706"])
    ax.set_ylabel("TTFT (ms)")
    ax.set_title("Độ trễ phản hồi đầu tiên theo nhóm mô hình")
    plt.xticks(rotation=12, ha="right")
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
