"""Lời giải đầy đủ cho bài tập GenAI-04: Tool Calling, AI Agents và Agent Workflows."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError

ORDERS_DB = {
    "ORD-1024": {"found": True, "order_id": "ORD-1024", "item": "Bàn phím cơ", "amount_vnd": 1200000, "days_since_delivery": 5},
}


class OrderLookupArgs(BaseModel):
    order_id: str = Field(pattern=r"^ORD-\d{4}$")


class RefundCalcArgs(BaseModel):
    amount_vnd: int = Field(gt=0)
    days_since_delivery: int = Field(ge=0, le=365)


def lookup_order(args: OrderLookupArgs) -> dict[str, Any]:
    row = ORDERS_DB.get(args.order_id)
    if not row:
        return {"found": False, "order_id": args.order_id}
    return dict(row)


def calculate_refund(args: RefundCalcArgs) -> dict[str, Any]:
    if args.days_since_delivery <= 7:
        return {"eligible": True, "refund_vnd": args.amount_vnd, "fee_vnd": 0}
    return {"eligible": False, "refund_vnd": 0, "fee_vnd": 0}


@dataclass(frozen=True)
class ToolSpec:
    args_model: type[BaseModel]
    fn: Callable[[Any], dict[str, Any]]


TOOL_REGISTRY = {
    "lookup_order": ToolSpec(OrderLookupArgs, lookup_order),
    "calculate_refund": ToolSpec(RefundCalcArgs, calculate_refund),
}


def dispatch_tool(tool_name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    spec = TOOL_REGISTRY.get(tool_name)
    if spec is None:
        return {"ok": False, "error": f"Tool không hợp lệ: {tool_name}", "latency_ms": 0.0}
    try:
        validated = spec.args_model.model_validate(raw_args)
    except ValidationError as exc:
        err = exc.errors()[0]
        return {
            "ok": False,
            "error": f"Sai tham số tại {err['loc']}: {err['msg']}",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }
    return {
        "ok": True,
        "data": spec.fn(validated),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
    }


def run_agent_loop(planner: Callable[[list[dict[str, Any]]], dict[str, Any]], max_steps: int = 5) -> dict[str, Any]:
    history: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    for step in range(1, max_steps + 1):
        action = planner(history)
        if action["type"] == "final":
            return {"status": "COMPLETED", "steps": step, "answer": action["text"], "trace": trace}
        obs = dispatch_tool(action["tool"], action["args"])
        trace.append({"step": step, "tool": action["tool"], "ok": obs["ok"], "obs": obs})
        history.append({"tool": action["tool"], **obs})
    return {"status": "STOPPED_MAX_STEPS", "steps": max_steps, "answer": "Đã chạm giới hạn bước.", "trace": trace}


def run_fixed_refund_workflow(order_id: str) -> dict[str, Any]:
    s1 = dispatch_tool("lookup_order", {"order_id": order_id})
    if not s1["ok"] or not s1["data"].get("found"):
        return {"status": "NOT_FOUND", "steps": 1, "message": f"Không tìm thấy đơn {order_id}."}
    order = s1["data"]
    s2 = dispatch_tool(
        "calculate_refund",
        {"amount_vnd": order["amount_vnd"], "days_since_delivery": order["days_since_delivery"]},
    )
    refund = s2["data"]
    return {
        "status": "COMPLETED",
        "steps": 2,
        "message": f"Đơn {order_id} hoàn {refund['refund_vnd']:,} đồng (eligible={refund['eligible']}).",
    }


def self_healing_planner(history: list[dict[str, Any]]) -> dict[str, Any]:
    if not history:
        return {"type": "tool", "tool": "lookup_order", "args": {"order_id": "1024"}}
    last = history[-1]
    if not last["ok"] and "^ORD-" in last.get("error", ""):
        return {"type": "tool", "tool": "lookup_order", "args": {"order_id": "ORD-1024"}}
    if last["tool"] == "lookup_order" and last["ok"]:
        d = last["data"]
        return {
            "type": "tool",
            "tool": "calculate_refund",
            "args": {"amount_vnd": d["amount_vnd"], "days_since_delivery": d["days_since_delivery"]},
        }
    d = last["data"]
    return {"type": "final", "text": f"Hoàn tiền {d['refund_vnd']:,} đồng."}


def main() -> None:
    bad = dispatch_tool("lookup_order", {"order_id": "1024"})
    good = dispatch_tool("lookup_order", {"order_id": "ORD-1024"})
    assert not bad["ok"] and good["ok"]
    print("Ex1 lookup validation ok")

    ref = dispatch_tool("calculate_refund", {"amount_vnd": 1200000, "days_since_delivery": 5})
    assert ref["ok"] and ref["data"]["refund_vnd"] == 1200000
    print("Ex2 refund=", ref["data"])

    loop_guard = run_agent_loop(lambda _h: {"type": "tool", "tool": "lookup_order", "args": {"order_id": "bad"}}, max_steps=3)
    assert loop_guard["status"] == "STOPPED_MAX_STEPS" and loop_guard["steps"] == 3
    print(f"Ex3 loop_guard={loop_guard['status']} steps={loop_guard['steps']}")

    wf_ok = run_fixed_refund_workflow("ORD-1024")
    wf_missing = run_fixed_refund_workflow("ORD-9999")
    assert wf_ok["steps"] == 2 and wf_missing["status"] == "NOT_FOUND"
    print("Ex4 workflow:", wf_ok["message"])

    healed = run_agent_loop(self_healing_planner, max_steps=5)
    assert healed["status"] == "COMPLETED" and healed["steps"] == 4
    print(f"Ex5 healed status={healed['status']} steps={healed['steps']} ans={healed['answer']}")


if __name__ == "__main__":
    main()
