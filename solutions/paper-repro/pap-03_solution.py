"""Lời giải tham khảo PAP-03 (Dạng A-F): Thẩm định Repo và tái lập lõi PyTorch nn.Module."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class ResidualGatedUnit(nn.Module):
    """Dạng B/D: Khối Pre-LN Residual Gated tối giản dùng các lớp torch.nn tiêu chuẩn."""

    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc_val = nn.Linear(dim, dim)
        self.fc_gate = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.drop(self.act(self.fc_val(h)) * torch.sigmoid(self.fc_gate(h)))


def score_official_repo_readiness(checks: dict[str, bool]) -> dict[str, object]:
    """Dạng A: Chấm điểm khả năng tái lập dựa trên 6 tiêu chí repo chính thức."""
    keys = [
        "linked_from_paper_or_org",
        "pinned_dependencies",
        "deterministic_seed_script",
        "clean_train_test_split",
        "pretrained_weights_or_logs",
        "standard_library_modules",
    ]
    passed = sum(1 for k in keys if checks.get(k, False))
    verdict = "READY_TO_REPRODUCE" if passed >= 5 else ("PARTIAL_NEEDS_AUDIT" if passed >= 3 else "HIGH_RISK_AVOID")
    return {"passed": passed, "total": len(keys), "verdict": verdict}


def verify_block_shape_grad_and_seed(dim: int = 16, batch_size: int = 8) -> dict[str, object]:
    """Dạng C/D: Sửa lỗi quên .eval() khi kiểm tra seed determinism và kiểm tra shape + gradient."""
    x = torch.randn(batch_size, dim, generator=torch.Generator().manual_seed(7))
    target = torch.zeros(batch_size, dim)

    torch.manual_seed(42)
    blk_a = ResidualGatedUnit(dim=dim, dropout=0.2)
    blk_a.train()
    loss = nn.MSELoss()(blk_a(x), target)
    loss.backward()
    grad_norm = float(blk_a.fc_val.weight.grad.norm().item())

    # Đặt model.eval() tắt Dropout trước khi kiểm tra tính tái lập theo SEED
    torch.manual_seed(42)
    blk_ref = ResidualGatedUnit(dim=dim, dropout=0.2)
    blk_ref.eval()
    torch.manual_seed(42)
    blk_copy = ResidualGatedUnit(dim=dim, dropout=0.2)
    blk_copy.eval()
    with torch.no_grad():
        out_ref = blk_ref(x)
        max_diff = float((out_ref - blk_copy(x)).abs().max().item())

    return {
        "out_shape": list(out_ref.shape),
        "grad_ok": bool(np.isfinite(grad_norm) and grad_norm > 0.0),
        "seed_max_diff": max_diff,
    }


if __name__ == "__main__":
    print("EX1_repo:", score_official_repo_readiness({"linked_from_paper_or_org": True, "pinned_dependencies": True, "deterministic_seed_script": True, "clean_train_test_split": True, "pretrained_weights_or_logs": False, "standard_library_modules": True}))
    torch.manual_seed(42)
    unit = ResidualGatedUnit(dim=8, dropout=0.0).eval()
    with torch.no_grad():
        out_u = unit(torch.ones(2, 8))
    print("EX2_unit:", {"shape": list(out_u.shape), "finite": bool(torch.isfinite(out_u).all())})
    print("EX3_repro:", verify_block_shape_grad_and_seed(dim=16, batch_size=8))
