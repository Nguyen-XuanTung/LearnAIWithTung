"""GEN-04: Tool Calling an toàn với Pydantic, Agent Loop và Agent Workflow."""

from __future__ import annotations

import os
import time
from typing import Callable, Literal

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
from pydantic import BaseModel, Field, ValidationError

SEED = 42


# === SNIPPET: tool_schemas | Định nghĩa Pydantic schema cho từng công cụ và Registry an toàn ===
class OrderLookupArgs(BaseModel):
    order_id: str = Field(pattern=r"^ORD-\d{4}$", description="Mã đơn dạng ORD-1234")


class RefundCalcArgs(BaseModel):
    amount_vnd: int = Field(gt=0, le=50_000_000)
    days_since_delivery: int = Field(ge=0, le=365)
    reason: Literal["defect", "change_mind"]


class PolicySearchArgs(BaseModel):
    topic: Literal["return", "shipping", "warranty"]


ORDERS_DB = {
    "ORD-1024": {"item": "Bàn phím cơ", "amount_vnd": 1200000, "days_since_delivery": 5, "status": "delivered"},
    "ORD-2048": {"item": "Áo khoác", "amount_vnd": 450000, "days_since_delivery": 12, "status": "delivered"},
}

POLICY_DB = {
    "return": "Hàng lỗi phần cứng được hoàn 100% trong 15 ngày; đổi ý trong 7 ngày chịu phí vận chuyển 30000 đồng.",
    "shipping": "Giao hỏa tốc nội thành trong 24 giờ, tiêu chuẩn 2-4 ngày.",
    "warranty": "Bảo hành điện tử 12 tháng theo mã đơn hàng.",
}


def tool_lookup_order(args: OrderLookupArgs) -> dict[str, object]:
    order = ORDERS_DB.get(args.order_id)
    if order is None:
        return {"found": False, "error": f"Không tìm thấy đơn {args.order_id}"}
    return {"found": True, "order_id": args.order_id, **order}


def tool_calculate_refund(args: RefundCalcArgs) -> dict[str, object]:
    if args.reason == "defect" and args.days_since_delivery <= 15:
        return {"eligible": True, "refund_vnd": args.amount_vnd, "fee_vnd": 0}
    if args.reason == "change_mind" and args.days_since_delivery <= 7:
        fee = 30000
        return {"eligible": True, "refund_vnd": max(0, args.amount_vnd - fee), "fee_vnd": fee}
    return {"eligible": False, "refund_vnd": 0, "fee_vnd": 0, "reason": "Quá hạn đổi trả"}


def tool_search_policy(args: PolicySearchArgs) -> dict[str, object]:
    return {"topic": args.topic, "policy": POLICY_DB[args.topic]}


TOOL_REGISTRY: dict[str, tuple[type[BaseModel], Callable[[BaseModel], dict[str, object]]]] = {
    "lookup_order": (OrderLookupArgs, tool_lookup_order),
    "calculate_refund": (RefundCalcArgs, tool_calculate_refund),
    "search_policy": (PolicySearchArgs, tool_search_policy),
}


# === SNIPPET: safe_dispatcher | Safe Tool Dispatcher có Pydantic validation và Trace Log ===
def dispatch_tool(tool_name: str, raw_args: dict[str, object]) -> dict[str, object]:
    """Kiểm tra Allowlist + Pydantic schema trước khi gọi hàm Python thật."""
    t0 = time.perf_counter()
    if tool_name not in TOOL_REGISTRY:
        return {
            "ok": False,
            "error": f"Công cụ '{tool_name}' không nằm trong danh sách cho phép.",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }
    schema_cls, fn = TOOL_REGISTRY[tool_name]
    try:
        validated = schema_cls.model_validate(raw_args)
    except ValidationError as exc:
        first_err = exc.errors()[0]
        return {
            "ok": False,
            "error": f"Sai tham số tại {first_err['loc']}: {first_err['msg']}",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }
    result = fn(validated)
    return {"ok": True, "data": result, "latency_ms": round((time.perf_counter() - t0) * 1000, 3)}


# === SNIPPET: agent_loop | Agent Loop có ngân sách max_steps và phục hồi lỗi Schema ===
def run_agent_loop(
    user_query: str,
    planner_fn: Callable[[str, list[dict[str, object]], int], dict[str, object]],
    max_steps: int = 5,
) -> dict[str, object]:
    """Chạy vòng lặp Think -> Call Tool -> Observe có chặn max_steps chống treo vô hạn."""
    trace: list[dict[str, object]] = []
    for step in range(1, max_steps + 1):
        action = planner_fn(user_query, trace, step)
        if action.get("type") == "final_answer":
            return {
                "status": "COMPLETED",
                "steps_used": step,
                "answer": action["content"],
                "trace": trace,
            }
        tool_name = str(action.get("tool", ""))
        raw_args = dict(action.get("args", {}))  # type: ignore[arg-type]
        obs = dispatch_tool(tool_name, raw_args)
        trace.append({"step": step, "tool": tool_name, "args": raw_args, "observation": obs})
    return {
        "status": "STOPPED_MAX_STEPS",
        "steps_used": max_steps,
        "answer": "Đã đạt giới hạn bước tối đa, chuyển yêu cầu sang nhân viên hỗ trợ.",
        "trace": trace,
    }


def deterministic_support_planner(query: str, trace: list[dict[str, object]], step: int) -> dict[str, object]:
    """Mô phỏng Agent planner xử lý đơn hàng và tự sửa lỗi tham số khi Tool trả về lỗi."""
    if step == 1:
        # Cố tình mô phỏng LLM truyền sai định dạng mã đơn thiếu tiền tố ORD-
        return {"type": "tool_call", "tool": "lookup_order", "args": {"order_id": "1024"}}
    last_obs = trace[-1]["observation"]
    if not last_obs["ok"] and trace[-1]["tool"] == "lookup_order":
        # Nhận phản hồi lỗi Pydantic -> tự sửa lại đúng chuẩn ORD-1024
        return {"type": "tool_call", "tool": "lookup_order", "args": {"order_id": "ORD-1024"}}
    if trace[-1]["tool"] == "lookup_order" and last_obs["ok"]:
        order_data = last_obs["data"]
        return {
            "type": "tool_call",
            "tool": "calculate_refund",
            "args": {
                "amount_vnd": order_data["amount_vnd"],
                "days_since_delivery": order_data["days_since_delivery"],
                "reason": "defect",
            },
        }
    if trace[-1]["tool"] == "calculate_refund" and last_obs["ok"]:
        ref = last_obs["data"]
        return {
            "type": "final_answer",
            "content": f"Đơn ORD-1024 đủ điều kiện hoàn {ref['refund_vnd']:,} đồng (phí {ref['fee_vnd']} đồng).",
        }
    return {"type": "final_answer", "content": "Không thể xử lý yêu cầu."}


def run_fixed_workflow(order_id: str, reason: Literal["defect", "change_mind"]) -> dict[str, object]:
    """Workflow xác định 2 bước cố định cho bài toán tra cứu hoàn tiền đã rõ quy trình."""
    step1 = dispatch_tool("lookup_order", {"order_id": order_id})
    if not step1["ok"] or not step1["data"]["found"]:
        return {"status": "FAILED", "steps_used": 1, "answer": "Không tìm thấy đơn hàng."}
    d = step1["data"]
    step2 = dispatch_tool(
        "calculate_refund",
        {"amount_vnd": d["amount_vnd"], "days_since_delivery": d["days_since_delivery"], "reason": reason},
    )
    return {
        "status": "COMPLETED",
        "steps_used": 2,
        "answer": f"Đơn {order_id} hoàn {step2['data']['refund_vnd']:,} đồng.",
    }


def main() -> None:
    print("=== 1. Chạy Agent Loop với phục hồi lỗi Pydantic Schema và Trace Log ===")
    agent_res = run_agent_loop(
        "Kiểm tra giúp tôi đơn 1024 bị lỗi phần cứng có được hoàn tiền không?",
        deterministic_support_planner,
        max_steps=5,
    )
    print(f"Trạng thái: {agent_res['status']} | Số bước: {agent_res['steps_used']}")
    print(f"Câu trả lời cuối: {agent_res['answer']}")
    for row in agent_res["trace"]:
        print(f"  Step {row['step']} | tool={row['tool']} | ok={row['observation']['ok']} | obs={row['observation']}")

    print("\n=== 2. Kiểm chứng chặn vòng lặp vô hạn (max_steps=3) ===")
    loop_res = run_agent_loop(
        "Hỏi chính sách vô hạn",
        lambda _q, _t, _s: {"type": "tool_call", "tool": "search_policy", "args": {"topic": "return"}},
        max_steps=3,
    )
    print(f"Trạng thái chặn vòng lặp: {loop_res['status']} | Steps={loop_res['steps_used']}")

    print("\n=== 3. So sánh Workflow cố định vs Agent Loop ===")
    wf_res = run_fixed_workflow("ORD-1024", "defect")
    print(f"Fixed Workflow: status={wf_res['status']} | steps={wf_res['steps_used']} | {wf_res['answer']}")

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.bar(["Fixed Workflow", "Agent (Self-Repair)", "Loop Guard Cap"], [wf_res["steps_used"], agent_res["steps_used"], loop_res["steps_used"]], color=["#16a34a", "#2563eb", "#dc2626"])
    ax.set_ylabel("Số bước thực thi")
    ax.set_title("So sánh số bước: Workflow vs Agent Loop")
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
