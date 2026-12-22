"""GEN-04: gọi công cụ an toàn, vòng lặp agent và workflow cố định.

Không gọi mô hình nào. Các lời gọi công cụ mà "mô hình" đề xuất được viết tay, và bộ lập kế hoạch là một
kịch bản viết sẵn đóng vai mô hình. Phần chạy thật là bộ kiểm tra lời gọi (danh sách cho phép, Pydantic),
vòng lặp có giới hạn bước, và phép đếm số ký tự phải gửi cho mô hình ở mỗi lượt.
"""

from __future__ import annotations

import json
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


# === SNIPPET: tool_schemas | Schema Pydantic cho từng công cụ và danh sách cho phép ===
class OrderLookupArgs(BaseModel):
    """Tra một đơn hàng theo mã."""

    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^ORD-\d{4}$", description="Mã đơn dạng ORD-1234")


class RefundCalcArgs(BaseModel):
    """Tính số tiền hoàn theo chính sách đổi trả."""

    model_config = ConfigDict(extra="forbid")
    amount_vnd: int = Field(gt=0, le=50_000_000)
    days_since_delivery: int = Field(ge=0, le=365)
    reason: Literal["defect", "change_mind"]


class PolicySearchArgs(BaseModel):
    """Đọc một mục chính sách."""

    model_config = ConfigDict(extra="forbid")
    topic: Literal["return", "shipping", "warranty"]


ORDERS_DB = {
    "ORD-1024": {"item": "Bàn phím cơ", "amount_vnd": 1200000, "days_since_delivery": 5},
    "ORD-2048": {"item": "Áo khoác", "amount_vnd": 450000, "days_since_delivery": 12},
}

POLICY_DB = {
    "return": "Lỗi phần cứng hoàn 100% trong 15 ngày; đổi ý trong 7 ngày, trừ 30000 đồng phí vận chuyển.",
    "shipping": "Hỏa tốc nội thành trong 24 giờ, tiêu chuẩn 2 đến 4 ngày.",
    "warranty": "Bảo hành điện tử 12 tháng theo mã đơn.",
}


def tool_lookup_order(args: OrderLookupArgs) -> dict[str, object]:
    order = ORDERS_DB.get(args.order_id)
    if order is None:
        return {"found": False}
    return {"found": True, "order_id": args.order_id, **order}


def tool_calculate_refund(args: RefundCalcArgs) -> dict[str, object]:
    if args.reason == "defect" and args.days_since_delivery <= 15:
        return {"eligible": True, "refund_vnd": args.amount_vnd}
    if args.reason == "change_mind" and args.days_since_delivery <= 7:
        return {"eligible": True, "refund_vnd": args.amount_vnd - 30000}
    return {"eligible": False, "refund_vnd": 0}


def tool_search_policy(args: PolicySearchArgs) -> dict[str, object]:
    return {"topic": args.topic, "policy": POLICY_DB[args.topic]}


TOOL_REGISTRY: dict[str, tuple[type[BaseModel], Callable]] = {
    "lookup_order": (OrderLookupArgs, tool_lookup_order),
    "calculate_refund": (RefundCalcArgs, tool_calculate_refund),
    "search_policy": (PolicySearchArgs, tool_search_policy),
}


def tool_schemas_json() -> str:
    """Danh sách công cụ gửi kèm prompt: tên, mô tả và JSON Schema của tham số."""
    tools = [
        {"name": name, "description": model.__doc__, "parameters": model.model_json_schema()}
        for name, (model, _) in TOOL_REGISTRY.items()
    ]
    return json.dumps(tools, ensure_ascii=False)


# === SNIPPET: safe_dispatcher | Kiểm tra từng lời gọi trước khi chạy hàm thật ===
def dispatch_tool(tool_name: str, raw_args: dict[str, object]) -> dict[str, object]:
    """Tên phải có trong danh sách cho phép, tham số phải qua Pydantic; lỗi trả về như một quan sát."""
    if tool_name not in TOOL_REGISTRY:
        return {"ok": False, "error": f"không có công cụ {tool_name}"}
    schema_cls, fn = TOOL_REGISTRY[tool_name]
    try:
        validated = schema_cls.model_validate(raw_args)
    except ValidationError as exc:
        err = exc.errors()[0]
        field = ".".join(str(x) for x in err["loc"])
        return {"ok": False, "error": f"{field}: {err['type']}"}
    return {"ok": True, "data": fn(validated)}


PROPOSED_CALLS = [
    ("đúng", "lookup_order", {"order_id": "ORD-1024"}),
    ("thiếu tiền tố", "lookup_order", {"order_id": "1024"}),
    ("chèn SQL", "lookup_order", {"order_id": "ORD-1024' OR '1'='1"}),
    ("mã không có", "lookup_order", {"order_id": "ORD-9999"}),
    ("số có dấu chấm", "calculate_refund", {"amount_vnd": "1.200.000", "days_since_delivery": 5, "reason": "defect"}),
    ("số dạng chuỗi", "calculate_refund", {"amount_vnd": "1200000", "days_since_delivery": 5, "reason": "defect"}),
    ("ngày âm", "calculate_refund", {"amount_vnd": 1200000, "days_since_delivery": -2, "reason": "defect"}),
    ("lý do lạ", "calculate_refund", {"amount_vnd": 1200000, "days_since_delivery": 5, "reason": "lỗi"}),
    ("thêm trường", "calculate_refund", {"amount_vnd": 1200000, "days_since_delivery": 5, "reason": "defect",
                                         "approved": True}),
    ("công cụ lạ", "delete_order", {"order_id": "ORD-1024"}),
]


def verdict(result: dict[str, object]) -> str:
    if not result["ok"]:
        return str(result["error"])
    data = result["data"]
    return "chạy, không thấy đơn" if data.get("found") is False else "chạy"


def short_args(args: dict[str, object]) -> str:
    return "(" + ", ".join(str(v) for v in args.values()) + ")"


# === SNIPPET: agent_loop | Vòng lặp có giới hạn bước, chặn lời gọi lặp lại, và workflow cố định ===
def run_agent_loop(planner: Callable, query: str, max_steps: int = 5, stop_repeats: bool = False) -> dict:
    """Mỗi bước hỏi planner (vai mô hình) một hành động. Dừng khi có câu trả lời, khi hết bước,
    hoặc khi planner đề xuất lại đúng một lời gọi đã chạy."""
    trace: list[dict] = []
    for step in range(1, max_steps + 1):
        action = planner(query, trace)
        if action["type"] == "answer":
            return {"status": "XONG", "model_calls": step, "answer": action["text"], "trace": trace}
        call = (action["tool"], json.dumps(action["args"], sort_keys=True))
        if stop_repeats and any((t["tool"], json.dumps(t["args"], sort_keys=True)) == call for t in trace):
            return {"status": "DỪNG VÌ LẶP", "model_calls": step, "answer": None, "trace": trace}
        obs = dispatch_tool(action["tool"], action["args"])
        trace.append({"tool": action["tool"], "args": action["args"], "obs": obs})
    return {"status": "HẾT BƯỚC", "model_calls": max_steps, "answer": None, "trace": trace}


def scripted_planner(_query: str, trace: list[dict]) -> dict:
    """Kịch bản viết sẵn đóng vai mô hình: lần đầu quên tiền tố ORD-, đọc lỗi rồi sửa."""
    if not trace:
        return {"type": "tool", "tool": "lookup_order", "args": {"order_id": "1024"}}
    last = trace[-1]
    if last["tool"] == "lookup_order" and not last["obs"]["ok"] and "order_id" in last["obs"]["error"]:
        return {"type": "tool", "tool": "lookup_order", "args": {"order_id": "ORD-" + last["args"]["order_id"]}}
    if last["tool"] == "lookup_order" and last["obs"]["ok"]:
        d = last["obs"]["data"]
        return {"type": "tool", "tool": "calculate_refund",
                "args": {"amount_vnd": d["amount_vnd"], "days_since_delivery": d["days_since_delivery"],
                         "reason": "defect"}}
    if last["tool"] == "calculate_refund" and last["obs"]["ok"]:
        return {"type": "answer", "text": f"Đơn ORD-1024 được hoàn {last['obs']['data']['refund_vnd']} đồng."}
    return {"type": "answer", "text": "Không xử lý được, chuyển nhân viên."}


def stuck_planner(_query: str, _trace: list[dict]) -> dict:
    """Kịch bản planner kẹt: đề xuất mãi một lời gọi."""
    return {"type": "tool", "tool": "search_policy", "args": {"topic": "return"}}


def run_fixed_workflow(order_id: str, reason: str) -> dict:
    """Thứ tự bước do code quyết định: tra đơn rồi tính tiền, không hỏi mô hình bước nào kế tiếp."""
    obs1 = dispatch_tool("lookup_order", {"order_id": order_id})
    if not obs1["ok"] or not obs1["data"]["found"]:
        return {"status": "KHÔNG THẤY ĐƠN", "observations": [obs1]}
    d = obs1["data"]
    obs2 = dispatch_tool("calculate_refund", {"amount_vnd": d["amount_vnd"],
                                              "days_since_delivery": d["days_since_delivery"], "reason": reason})
    return {"status": "XONG", "observations": [obs1, obs2]}


# === SNIPPET: prompt_size | Số ký tự gửi cho mô hình ở mỗi lượt ===
SYSTEM = "Bạn là trợ lý hỗ trợ đơn hàng. Chỉ dùng công cụ được liệt kê. Trả lời ngắn, nêu số tiền."
QUERY = "Đơn 1024 bị lỗi phần cứng, tôi có được hoàn tiền không?"


def agent_prompt_sizes(trace: list[dict], model_calls: int) -> tuple[int, list[int], list[int]]:
    """Lượt t gửi lại prompt gốc P cùng mọi lời gọi và quan sát trước đó."""
    p = len(SYSTEM) + len(tool_schemas_json()) + len(QUERY)
    items = [len(json.dumps({"tool": t["tool"], "args": t["args"]}, ensure_ascii=False))
             + len(json.dumps(t["obs"], ensure_ascii=False)) for t in trace]
    sizes = [p + sum(items[: t - 1]) for t in range(1, model_calls + 1)]
    return p, items, sizes


def workflow_prompt_size(observations: list[dict]) -> int:
    """Workflow chỉ hỏi mô hình một lần để viết câu trả lời từ hai quan sát; không cần gửi schema công cụ."""
    return len(SYSTEM) + len(QUERY) + sum(len(json.dumps(o, ensure_ascii=False)) for o in observations)


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    print("=== 1. Mười lời gọi viết tay qua bộ kiểm tra ===")
    for label, tool, args in PROPOSED_CALLS:
        print(f"{label}: {verdict(dispatch_tool(tool, args))}")

    print("\n=== 2. Vòng lặp agent với planner viết sẵn ===")
    res = run_agent_loop(scripted_planner, QUERY)
    for i, t in enumerate(res["trace"], start=1):
        print(f"bước {i}: {t['tool']}{short_args(t['args'])}")
        print(f"  -> {verdict(t['obs'])}")
    print(f"bước {res['model_calls']}: {res['answer']}")
    print(f"{res['status']}: {res['model_calls']} lượt hỏi mô hình, {len(res['trace'])} lời gọi công cụ")

    print("\n=== 3. Planner kẹt ===")
    stuck = run_agent_loop(stuck_planner, "Chính sách đổi trả?", max_steps=5)
    print(f"chỉ có max_steps=5: {stuck['status']} sau {len(stuck['trace'])} lời gọi")
    guard = run_agent_loop(stuck_planner, "Chính sách đổi trả?", max_steps=5, stop_repeats=True)
    print(f"thêm chặn lặp: {guard['status']} sau {len(guard['trace'])} lời gọi")

    print("\n=== 4. Workflow cố định ===")
    wf = run_fixed_workflow("ORD-1024", "defect")
    print(f"{wf['status']}: 2 lời gọi công cụ, 0 lượt hỏi mô hình")
    print(f"tiền hoàn: {wf['observations'][1]['data']['refund_vnd']} đồng")

    print("\n=== 5. Ký tự gửi cho mô hình ===")
    p, items, sizes = agent_prompt_sizes(res["trace"], res["model_calls"])
    print(f"P = {p}, trong đó schema công cụ {len(tool_schemas_json())}")
    print("lời gọi kèm quan sát: " + " ".join(str(x) for x in items))
    print("agent, từng lượt: " + " ".join(str(x) for x in sizes))
    print(f"agent, cộng {len(sizes)} lượt: {sum(sizes)}")
    print(f"workflow, 1 lượt viết trả lời: {workflow_prompt_size(wf['observations'])}")


if __name__ == "__main__":
    main()
