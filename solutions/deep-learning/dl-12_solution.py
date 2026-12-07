"""Lời giải tham khảo DL-12 (4 dạng bài tập): Regularization và Normalization trong PyTorch."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn


def analyze_reg_norm_snippet() -> dict[str, object]:
    """Dạng A (Đọc code): Phân tích Dropout, param_groups, BatchNorm và LayerNorm."""
    return {
        "no_decay_targets": "bias và tham số 1D (BatchNorm/LayerNorm)",
        "bn_requires_eval_for_n1": True,
        "layernorm_depends_on_batch": False,
        "spatial_dropout_class": "nn.Dropout2d",
    }


def split_decay_param_groups(model: nn.Module, weight_decay: float = 0.01) -> list[dict[str, object]]:
    """Dạng B (Chỉnh sửa code): Tách riêng trọng số 2D+ chịu weight_decay và bias/1D giữ 0.0."""
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def fixed_bn_dropout_inference(x_train_batch: torch.Tensor, x_single: torch.Tensor) -> dict[str, object]:
    """Dạng C (Debug): Sửa 3 lỗi: đặt bias=False trước BN, bỏ Dropout khỏi đầu ra logits, bật eval()+no_grad()."""
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(x_train_batch.shape[1], 8, bias=False),
        nn.BatchNorm1d(8),
        nn.ReLU(),
        nn.Dropout(p=0.4),
        nn.Linear(8, 2),
    )
    model.train()
    _ = model(x_train_batch)  # Cập nhật running stats trên batch N >= 2

    model.eval()
    with torch.no_grad():
        out1 = model(x_single)
        out2 = model(x_single)
    max_diff = float(torch.max(torch.abs(out1 - out2)).item())
    return {
        "single_out_shape": tuple(out1.shape),
        "deterministic_diff": max_diff,
        "requires_grad": bool(out1.requires_grad),
    }


def compare_regularization_configs() -> dict[str, dict[str, float]]:
    """Dạng D (So sánh): So sánh Baseline vs Dropout+AdamW vs BN+Dropout+EarlyStopping."""
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(500, 14)).astype(np.float32)
    sig = X[:, 0] ** 2 - X[:, 1] ** 2 + 0.7 * X[:, 2] * X[:, 3] - 0.5
    y = (rng.random(500) < (1.0 / (1.0 + np.exp(-2.0 * sig)))).astype(np.float32)

    X_tr, y_tr = torch.from_numpy(X[:150]), torch.from_numpy(y[:150]).unsqueeze(1)
    X_va, y_va = torch.from_numpy(X[150:280]), torch.from_numpy(y[150:280]).unsqueeze(1)
    X_te, y_te = torch.from_numpy(X[280:]), torch.from_numpy(y[280:]).unsqueeze(1)
    criterion = nn.BCEWithLogitsLoss()

    res: dict[str, dict[str, float]] = {}
    for name, drop_p, use_bn, wd, use_es in [
        ("Baseline", 0.0, False, 0.0, False),
        ("Drop+AdamW", 0.35, False, 0.05, False),
        ("BN+Drop+ES", 0.30, True, 0.05, True),
    ]:
        torch.manual_seed(42)
        m = nn.Sequential(
            nn.Linear(14, 64, bias=not use_bn),
            nn.BatchNorm1d(64) if use_bn else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(drop_p),
            nn.Linear(64, 1),
        )
        opt = torch.optim.AdamW(split_decay_param_groups(m, wd), lr=0.01)
        best_loss = float("inf")
        best_state = None
        patience_cnt = 0

        for _ in range(80):
            m.train()
            opt.zero_grad(set_to_none=True)
            criterion(m(X_tr), y_tr).backward()
            opt.step()

            m.eval()
            with torch.no_grad():
                va_loss = float(criterion(m(X_va), y_va).item())
            if use_es:
                if va_loss < best_loss - 1e-4:
                    best_loss = va_loss
                    best_state = copy.deepcopy(m.state_dict())
                    patience_cnt = 0
                else:
                    patience_cnt += 1
                    if patience_cnt >= 12:
                        break
        if use_es and best_state is not None:
            m.load_state_dict(best_state)
        m.eval()
        with torch.no_grad():
            logits = m(X_te)
            te_loss = float(criterion(logits, y_te).item())
            te_acc = float(((torch.sigmoid(logits) >= 0.5).float() == y_te).float().mean().item())
        res[name] = {"test_loss": round(te_loss, 4), "test_acc": round(te_acc, 4)}
    return res


if __name__ == "__main__":
    print("EX1:", analyze_reg_norm_snippet())
    probe = nn.Sequential(nn.Linear(8, 16, bias=False), nn.BatchNorm1d(16), nn.Linear(16, 2))
    groups = split_decay_param_groups(probe, weight_decay=0.02)
    print(
        "EX2:",
        {
            "decay_numel": sum(p.numel() for p in groups[0]["params"]),
            "no_decay_numel": sum(p.numel() for p in groups[1]["params"]),
        },
    )
    torch.manual_seed(42)
    print("EX3:", fixed_bn_dropout_inference(torch.randn(8, 4), torch.randn(1, 4)))
    print("EX4:", compare_regularization_configs())
