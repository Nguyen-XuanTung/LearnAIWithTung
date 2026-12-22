"""GEN-01: Prompt rõ ràng, đầu ra có cấu trúc kiểm bằng Pydantic, và vòng sửa lỗi.

Không gọi API nào. Mười đầu ra ở mục 2 do bài tự viết để mô phỏng các lỗi hay gặp; mô hình ở mục 3 là
một kịch bản viết sẵn. Phần kiểm tra (json, Pydantic) là thật: kết quả in ra là hành vi của thư viện.
"""

from __future__ import annotations

import json
import math
import re
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


# === SNIPPET: pydantic_schema | Schema đầu ra bằng Pydantic v2 và prompt có schema ===
class ReviewExtraction(BaseModel):
    """Cấu trúc đầu ra bắt buộc khi trích xuất phản hồi khách hàng."""

    category: Literal["electronics", "home", "fashion", "delivery", "service"]
    sentiment: Literal["positive", "negative"]
    urgency: Literal["low", "medium", "high"]
    rating_estimate: int = Field(ge=1, le=5)
    key_issues: list[str] = Field(min_length=1, max_length=3)


def build_extraction_prompt(review_text: str) -> str:
    """Phần cố định (vai trò, quy tắc, schema, ví dụ) đứng trước; câu cần xử lý đứng cuối."""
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


# === SNIPPET: parse_check | Tách khối JSON và kiểm ba tầng: json thô, sau khi tách, Pydantic ===
def extract_json_block(raw_text: str) -> str:
    """Bỏ rào markdown hoặc chữ thừa quanh khối JSON."""
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    if fenced:
        return fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()
    return text


def json_ok(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False


def check_output(raw_text: str) -> tuple[bool, bool, str]:
    """(json.loads trên chuỗi thô, json.loads sau khi tách khối, kết quả Pydantic: 'đạt' hoặc loại lỗi đầu tiên)."""
    block = extract_json_block(raw_text)
    try:
        ReviewExtraction.model_validate_json(block)
        verdict = "đạt"
    except ValidationError as exc:
        verdict = exc.errors()[0]["type"]
    return json_ok(raw_text), json_ok(block), verdict


GOOD = '{"category":"delivery","sentiment":"negative","urgency":"high","rating_estimate":1,"key_issues":["giao cham"]}'
RAW_CASES = [
    ("đúng", GOOD),
    ("lời dẫn và rào", "Dưới đây là kết quả:\n```json\n" + GOOD + "\n```"),
    ("rating 0", GOOD.replace('"rating_estimate":1', '"rating_estimate":0')),
    ("category lạ", GOOD.replace('"delivery"', '"shipping"')),
    ('rating "4"', GOOD.replace('"rating_estimate":1', '"rating_estimate":"4"')),
    ("phẩy thừa", GOOD[:-1] + ",}"),
    ("nháy đơn", GOOD.replace('"', "'")),
    ("key_issues rỗng", GOOD.replace('["giao cham"]', "[]")),
    ("thừa trường", GOOD[:-1] + ',"note":"giao lúc 9h"}'),
    ("thiếu urgency", GOOD.replace('"urgency":"high",', "")),
]


class StrictReviewExtraction(ReviewExtraction):
    """Cùng schema nhưng không nhận trường lạ và không tự đổi kiểu (chuỗi "4" không thành số 4)."""

    model_config = ConfigDict(extra="forbid", strict=True)


def strict_verdict(raw_text: str) -> str:
    try:
        StrictReviewExtraction.model_validate_json(extract_json_block(raw_text))
        return "đạt"
    except ValidationError as exc:
        return exc.errors()[0]["type"]


# === SNIPPET: retry_loop | Vòng sửa lỗi: gửi lỗi Pydantic ngược lại cho mô hình ===
def parse_with_retry(
    prompt: str,
    llm_callable: Callable[[str, str | None], str],
    max_retries: int = 2,
) -> tuple[ReviewExtraction, int, list[str]]:
    """Gọi mô hình, kiểm bằng Pydantic; sai thì gửi lỗi kèm lần gọi sau, tối đa max_retries lần thử lại."""
    error_feedback: str | None = None
    feedbacks: list[str] = []
    for attempt in range(1, max_retries + 2):
        raw_out = llm_callable(prompt, error_feedback)
        try:
            return ReviewExtraction.model_validate_json(extract_json_block(raw_out)), attempt, feedbacks
        except ValidationError as exc:
            err = exc.errors()[0]
            error_feedback = f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
            feedbacks.append(error_feedback)
    raise RuntimeError(f"Sau {max_retries + 1} lần gọi vẫn sai schema: {error_feedback}")


def scripted_llm(responses: list[str]) -> Callable[[str, str | None], str]:
    """Mô hình giả lập theo kịch bản: trả lần lượt các câu viết sẵn, bỏ qua nội dung prompt."""
    queue = list(responses)

    def call(_prompt: str, _feedback: str | None) -> str:
        return queue.pop(0)

    return call


def softmax_with_temperature(logits: list[float], tau: float) -> list[float]:
    m = max(logits)
    ex = [0.0 if z == -math.inf else math.exp((z - m) / tau) for z in logits]
    s = sum(ex)
    return [e / s for e in ex]


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    prompt = build_extraction_prompt("Giao hang qua cham, hop bi mop meo va thieu phu kien")
    schema_len = len(json.dumps(ReviewExtraction.model_json_schema(), ensure_ascii=False))
    print("=== 1. Prompt ===")
    print(f"Schema: {schema_len} ký tự, cả prompt: {len(prompt)} ký tự")
    print(f"Câu cần xử lý nằm ở cuối: {prompt.rstrip().endswith(repr('Giao hang qua cham, hop bi mop meo va thieu phu kien'))}")

    print("\n=== 2. Mười đầu ra mẫu ===")
    print(f"{'':16}{'thô':6}{'tách':6}Pydantic")
    passed = 0
    for label, raw in RAW_CASES:
        raw_ok, block_ok, verdict = check_output(raw)
        passed += verdict == "đạt"
        print(f"{label:16}{'đạt' if raw_ok else 'lỗi':6}{'đạt' if block_ok else 'lỗi':6}{verdict}")
    print(f"Pydantic nhận: {passed}/{len(RAW_CASES)}")
    print(f'rating "4" đọc thành: {ReviewExtraction.model_validate_json(RAW_CASES[4][1]).rating_estimate!r}')
    print("Bật extra='forbid' và strict=True:")
    for idx in (4, 8):
        print(f"  {RAW_CASES[idx][0]}: {strict_verdict(RAW_CASES[idx][1])}")

    print("\n=== 3. Vòng sửa lỗi với mô hình giả lập ===")
    llm = scripted_llm([RAW_CASES[1][1].replace('"rating_estimate":1', '"rating_estimate":0'), GOOD])
    parsed, attempts, feedbacks = parse_with_retry(prompt, llm)
    for i, fb in enumerate(feedbacks, start=1):
        print(f"Lần {i} lỗi, gửi lại: {fb}")
    print(f"Lần {attempts} đạt: rating_estimate = {parsed.rating_estimate}")

    print("\n=== 4. Nhiệt độ và chặn nhãn ngoài schema ===")
    logits = [2.0, 1.0, 0.0]
    print("logit: negative 2.0, positive 1.0, neutral 0.0")
    for tau in (1.0, 0.2):
        print(f"tau {tau}: " + " ".join(f"{p:.3f}" for p in softmax_with_temperature(logits, tau)))
    blocked = softmax_with_temperature([2.0, 1.0, -math.inf], 1.0)
    print("chặn neutral, tau 1.0: " + " ".join(f"{p:.3f}" for p in blocked))


if __name__ == "__main__":
    main()
