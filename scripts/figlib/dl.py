"""Figures for Deep Learning lessons."""

from __future__ import annotations

import json
import math
import re

import numpy as np
from matplotlib.patches import Circle

from . import BLUE, BLUE_TINT, INK, MUTED, ORANGE, ORANGE_TINT, ROOT, figure, new, pct, save

G = "dl"


def recorded_stdout(lesson: str) -> str:
    """stdout of a lesson's example as verify_examples.py recorded it."""
    path = ROOT / "src" / "generated" / "examples" / f"{lesson}.json"
    return json.loads(path.read_text(encoding="utf-8"))["stdout"]


# ---------------------------------------------------------------- dl-03

# The same weights as the mlp-forward-pass playground, so the figure and the lab agree.
W1 = np.array([[1.2, -0.8], [-0.5, 1.4]])
B1 = np.array([0.1, 0.2])
W2 = np.array([1.1, -0.9])
B2 = 0.0
X0 = np.array([1.0, -0.5])


def vn(v: float, digits: int = 2) -> str:
    """Comma decimal, minus sign, trailing zeros dropped: -1.0 -> −1, 1.87 -> 1,87."""
    s = f"{v:.{digits}f}".rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s.replace("-", "−").replace(".", ",")


@figure(G)
def mlp_221_fig() -> None:
    """Every number of one forward pass through a 2-2-1 network."""
    z1 = W1 @ X0 + B1
    h1 = np.maximum(z1, 0)
    z2 = float(W2 @ h1 + B2)
    yhat = 1 / (1 + math.exp(-z2))

    fig, ax = new(4.6, 3.1)
    ax.set_xlim(-0.2, 3.4)
    ax.set_ylim(-0.6, 2.75)
    ax.set_aspect("equal")
    ax.axis("off")
    xin = [(0.25, 1.85), (0.25, 0.15)]
    hid = [(1.65, 1.85), (1.65, 0.15)]
    out = (3.0, 1.0)
    r = 0.34

    def edge(a, b, w, frac):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#b8b2a7", lw=1.4, zorder=1)
        mx, my = a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac
        ax.text(mx, my, vn(w, 1), ha="center", va="center", fontsize=10.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=2)

    for i, a in enumerate(xin):
        for j, b in enumerate(hid):
            # Straight edges carry their weight in the middle, crossing edges near where they start,
            # so each label sits on its own edge and away from the crossing.
            edge(a, b, W1[j, i], frac=0.5 if i == j else 0.3)
    for j, a in enumerate(hid):
        edge(a, out, W2[j], frac=0.45)

    def node(p, fill, edgec, top, note=None, above=False):
        ax.add_patch(Circle(p, r, fc=fill, ec=edgec, lw=1.6, zorder=3))
        ax.text(p[0], p[1], top, ha="center", va="center", fontsize=12, fontweight="bold", zorder=4)
        if note:
            y = p[1] + r + 0.17 if above else p[1] - r - 0.17
            ax.text(p[0], y, note, ha="center", va="center", fontsize=10, color=MUTED, zorder=4)

    node(xin[0], "white", MUTED, vn(X0[0]))
    node(xin[1], "white", MUTED, vn(X0[1]))
    node(hid[0], BLUE_TINT, BLUE, vn(h1[0]), f"z = {vn(z1[0])}")
    node(hid[1], "#f1efea", MUTED, vn(h1[1]), f"z = {vn(z1[1])} → 0")
    node(out, ORANGE_TINT, ORANGE, vn(yhat), f"z = {vn(z2)}", above=True)
    for x, label in [(0.25, "Đầu vào"), (1.65, "Tầng ẩn\nReLU"), (3.0, "Đầu ra\nsigmoid")]:
        ax.text(x, 2.5, label, ha="center", va="center", fontsize=10.5, color=MUTED, linespacing=1.1)
    save(fig, G, "mlp-221", x=X0.tolist(), z1=[round(float(v), 4) for v in z1], h1=[round(float(v), 4) for v in h1],
         z2=round(z2, 4), yhat=round(yhat, 4))


def circles_models():
    """Train the two 2-16-2 networks exactly as examples/deep-learning/dl-03.py does."""
    import torch
    import torch.nn as nn
    from sklearn.datasets import make_circles
    from sklearn.model_selection import train_test_split

    seed = 42
    X, y = make_circles(n_samples=320, noise=0.08, factor=0.45, random_state=seed)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    X_tr_t = torch.from_numpy(X_tr.astype(np.float32))
    y_tr_t = torch.from_numpy(y_tr.astype(np.int64))
    X_te_t = torch.from_numpy(X_te.astype(np.float32))
    y_te_t = torch.from_numpy(y_te.astype(np.int64))
    criterion = nn.CrossEntropyLoss()

    def fit(model):
        opt = torch.optim.Adam(model.parameters(), lr=0.05)
        for _ in range(120):
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(X_tr_t), y_tr_t)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = float((model(X_te_t).argmax(dim=1) == y_te_t).float().mean().item())
        return model, acc

    # The example seeds once for its linear-collapse probe before building the models; repeat that
    # so the weights start from the same random state.
    torch.manual_seed(seed)
    nn.Linear(4, 8), nn.Linear(8, 2), torch.randn(5, 4)
    torch.manual_seed(seed)
    no_act, acc_no = fit(nn.Sequential(nn.Linear(2, 16), nn.Linear(16, 2)))
    torch.manual_seed(seed)
    relu, acc_relu = fit(nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2)))
    return (X_tr, y_tr, X_te, y_te), (no_act, acc_no), (relu, acc_relu)


@figure(G)
def mlp_circles_fig() -> None:
    import torch

    (X_tr, y_tr, X_te, y_te), (no_act, acc_no), (relu, acc_relu) = circles_models()
    out = recorded_stdout("dl-03")
    rec_no = float(re.search(r"không kích hoạt.*Test Acc=([\d.]+)", out).group(1))
    rec_relu = float(re.search(r"có ReLU.*Test Acc=([\d.]+)", out).group(1))
    if (round(acc_no, 4), round(acc_relu, 4)) != (rec_no, rec_relu):
        raise SystemExit(f"dl-03 circles: figure {acc_no:.4f}/{acc_relu:.4f} vs example {rec_no}/{rec_relu}")

    gx, gy = np.meshgrid(np.linspace(-1.5, 1.5, 241), np.linspace(-1.5, 1.5, 241))
    grid = torch.from_numpy(np.c_[gx.ravel(), gy.ravel()].astype(np.float32))
    for model, acc, name, title in [
        (no_act, acc_no, "mlp-circles-linear", "Không hàm kích hoạt"),
        (relu, acc_relu, "mlp-circles-relu", "Có ReLU"),
    ]:
        with torch.no_grad():
            pred = model(grid).argmax(dim=1).numpy().reshape(gx.shape)
        fig, ax = new(3.3, 3.6)
        ax.contourf(gx, gy, pred, levels=[-0.5, 0.5, 1.5], colors=[BLUE_TINT, ORANGE_TINT])
        ax.contour(gx, gy, pred, levels=[0.5], colors=[MUTED], linewidths=1.2)
        for cls, colour, marker in [(0, BLUE, "o"), (1, ORANGE, "s")]:
            m = y_te == cls
            ax.scatter(X_te[m, 0], X_te[m, 1], s=22, c=colour, marker=marker, edgecolors="white", linewidths=0.6, zorder=3)
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, fontsize=12.5)
        ax.text(0.5, -0.03, f"đoán đúng {pct(acc)} điểm kiểm tra", transform=ax.transAxes, ha="center", va="top",
                fontsize=11.5, color=INK)
        save(fig, G, name, test_acc=round(acc, 4), n_test=int(len(y_te)))
