"""Lời giải đầy đủ cho bài tập GenAI-01: Prompt Engineering và Structured Output."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

LOCAL_CSV = Path("datasets/product_reviews_vi.csv")
RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"


class ReviewSchema(BaseModel):
    category: Literal["electronics", "home", "fashion", "delivery", "service"]
    sentiment: Literal["positive", "negative"]
    urgency: Literal["low", "medium", "high"]


class ReviewV2(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    category: Literal["electronics", "home", "fashion", "delivery", "service"]
    sentiment: Literal["positive", "negative"]
    rating: int = Field(ge=1, le=5)
    summary_vi: str = Field(min_length=5, max_length=100)


def extract_and_validate(raw_text: str) -> ReviewSchema:
    match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if not match:
        raise ValueError("Không tìm thấy khối JSON hợp lệ.")
    payload = json.loads(match.group(0))
    return ReviewSchema.model_validate(payload)


def safe_retry(call_fn: Callable[[int, str | None], str], schema_cls: type[BaseModel], max_retries: int = 3) -> tuple[BaseModel, int]:
    last_error: str | None = None
    for attempt in range(1, max_retries + 1):
        raw = call_fn(attempt, last_error)
        try:
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not match:
                raise ValueError("Không tìm thấy khối JSON.")
            return schema_cls.model_validate(json.loads(match.group(0))), attempt
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = str(exc)
    raise RuntimeError(f"Thất bại sau {max_retries} lần thử: {last_error}")


def select_model_tier(
    candidates: list[dict[str, Any]],
    max_ttft_ms: int,
    min_json_pass_rate: float,
    max_cost_per_1m: float,
) -> dict[str, Any] | None:
    eligible = [
        m for m in candidates
        if m["ttft_ms"] <= max_ttft_ms
        and m["json_pass_rate"] >= min_json_pass_rate
        and m["cost_per_1m_usd"] <= max_cost_per_1m
    ]
    if not eligible:
        return None
    return min(eligible, key=lambda m: (m["cost_per_1m_usd"], m["ttft_ms"]))


def main() -> None:
    # Bài 1: Bóc markdown JSON
    raw_llm = 'Day la ket qua:\n```json\n{"category": "delivery", "sentiment": "negative", "urgency": "high"}\n```'
    parsed = extract_and_validate(raw_llm)
    assert parsed.urgency == "high"
    print("Ex1 parsed=", parsed.model_dump())

    # Bài 2: Schema ReviewV2 với ràng buộc rating và strip
    valid = ReviewV2.model_validate({
        "category": "home",
        "sentiment": "positive",
        "rating": 5,
        "summary_vi": "   San pham dung rat ben   ",
    })
    assert valid.summary_vi == "San pham dung rat ben"
    bad_caught = False
    try:
        ReviewV2.model_validate({"category": "home", "sentiment": "positive", "rating": 6, "summary_vi": "Tot"})
    except ValidationError:
        bad_caught = True
    assert bad_caught
    print("Ex2 Valid ok | Invalid raised ValidationError")

    # Bài 3: Retry an toàn dừng khi hỏng 3 lần
    stopped = False
    try:
        safe_retry(lambda _att, _err: "khong phai json", ReviewSchema, max_retries=3)
    except RuntimeError as exc:
        stopped = "3 lần thử" in str(exc)
    assert stopped
    print("Ex3 Stopped cleanly at max_retries=3")

    # Bài 4: Chạy trên 10 câu duy nhất từ product_reviews_vi.csv
    df = pd.read_csv(LOCAL_CSV if LOCAL_CSV.exists() else RAW_URL)
    unique_df = df.drop_duplicates(subset=["text"]).head(10).reset_index(drop=True)
    attempts_list: list[int] = []
    for _, row in unique_df.iterrows():
        def sim_call(attempt: int, _err: str | None, r=row) -> str:
            urgency = "high" if int(r["rating"]) == 1 else ("medium" if int(r["rating"]) == 2 else "low")
            if attempt == 1 and (urgency == "high" or r["category"] == "service"):
                return "```json\n{\"category\": \"" + str(r["category"]) + "\", \"sentiment\": \"invalid\"}\n```"
            return json.dumps({
                "category": str(r["category"]),
                "sentiment": "positive" if int(r["sentiment"]) == 1 else "negative",
                "urgency": urgency,
            })

        _, att = safe_retry(sim_call, ReviewSchema, max_retries=3)
        attempts_list.append(att)

    avg_att = sum(attempts_list) / len(attempts_list)
    print(f"Ex4 pass_rate=100.0% ({len(attempts_list)}/10), avg_attempts={avg_att:.2f}")

    # Bài 5: Bộ chọn model tier
    models = [
        {"name": "Small Local", "ttft_ms": 140, "cost_per_1m_usd": 0.0, "json_pass_rate": 0.94},
        {"name": "Fast API Mini", "ttft_ms": 260, "cost_per_1m_usd": 0.15, "json_pass_rate": 0.98},
        {"name": "Reasoning Flagship", "ttft_ms": 820, "cost_per_1m_usd": 2.50, "json_pass_rate": 0.995},
    ]
    chosen = select_model_tier(models, max_ttft_ms=300, min_json_pass_rate=0.97, max_cost_per_1m=0.5)
    assert chosen is not None and chosen["name"] == "Fast API Mini"
    print("Ex5 selected=", chosen["name"])


if __name__ == "__main__":
    main()
