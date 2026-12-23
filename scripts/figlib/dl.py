"""Figures for Deep Learning lessons."""

from __future__ import annotations

import json
import math
import re

import numpy as np
from matplotlib.patches import Circle
from matplotlib.ticker import NullLocator

from . import BLUE, BLUE_TINT, GREEN, INK, MUTED, ORANGE, ORANGE_TINT, ROOT, figure, new, pct, save, vn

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


# ---------------------------------------------------------------- dl-01 when deep learning helps

def _dl01_numbers() -> dict:
    """Metrics the dl-01 example printed; the figures show only these."""
    out = recorded_stdout("dl-01")
    auc = {name: float(v) for name, v in re.findall(r"^\s+(LogReg|HistGBDT|PyTorch MLP) .*ROC-AUC=([0-9.]+)$", out, re.M)}
    shift = {name: (float(a), float(b)) for name, a, b in
             re.findall(r"^(LogReg phẳng|PyTorch CNN) .*Test gốc=([0-9.]+) \| Dịch 1px=([0-9.]+)$", out, re.M)}
    assert set(auc) == {"LogReg", "HistGBDT", "PyTorch MLP"} and set(shift) == {"LogReg phẳng", "PyTorch CNN"}
    return {"auc": auc, "shift": shift}


@figure(G)
def dl01_table_fig() -> None:
    """ROC-AUC of three models on the 800-row churn table: the MLP is last."""
    n = _dl01_numbers()
    rows = [("Hồi quy logistic", n["auc"]["LogReg"], BLUE), ("Cây tăng cường", n["auc"]["HistGBDT"], BLUE),
            ("MLP PyTorch", n["auc"]["PyTorch MLP"], ORANGE)]
    fig, ax = new(3.9, 2.3)
    for i, (label, v, c) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([0.78, v], [y, y], color="#e3dfd6", lw=1.2, zorder=1)
        ax.scatter([v], [y], s=70, color=c, marker="s" if c == ORANGE else "o", zorder=3)
        ax.text(v + 0.004, y + 0.18, vn(v, 3), fontsize=10, color=c, va="bottom")
        ax.text(0.781, y + 0.18, label, fontsize=10, color=INK, va="bottom")
    ax.set_xlim(0.78, 0.875)
    ax.set_ylim(-0.5, len(rows) - 0.1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("ROC-AUC trên tập kiểm tra")
    ax.grid(axis="y", visible=False)
    save(fig, G, "dl-when-table", auc=n["auc"])


@figure(G)
def dl01_shift_fig() -> None:
    """Accuracy on digit images before and after shifting one pixel right."""
    n = _dl01_numbers()
    fig, ax = new(3.9, 3.0)
    series = [("Hồi quy logistic trên 64 pixel", n["shift"]["LogReg phẳng"], BLUE, "o"),
              ("CNN", n["shift"]["PyTorch CNN"], ORANGE, "s")]
    for (label, (a, b), c, m), dy in zip(series, (-5, 5)):
        ax.plot([0, 1], [a * 100, b * 100], color=c, lw=2, marker=m, ms=8, label=label)
        ax.text(-0.06, a * 100 + dy, f"{a * 100:.0f}%", ha="right", va="center", fontsize=10, color=c)
        ax.text(1.06, b * 100, f"{b * 100:.0f}%", ha="left", va="center", fontsize=10, color=c)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["ảnh gốc", "dịch phải 1 pixel"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0, 105)
    ax.set_ylabel("độ chính xác, %")
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    save(fig, G, "dl-when-shift", shift=n["shift"])


@figure(G)
def dl01_digit_fig() -> None:
    """One test digit and the same digit shifted one pixel right, as the example builds it."""
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    digits = load_digits()
    X = (digits.images / 16.0).astype(np.float32)
    _, X_te, _, y_te = train_test_split(X, digits.target, test_size=0.25, stratify=digits.target, random_state=42)
    shifted = np.zeros_like(X_te)
    shifted[:, :, 1:] = X_te[:, :, :-1]
    i = 0
    fig, axes = new(3.9, 2.1, ncols=2)
    for ax, img, title in ((axes[0], X_te[i], "ảnh gốc"), (axes[1], shifted[i], "dịch phải 1 pixel")):
        ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(MUTED)
    save(fig, G, "dl-when-digit", test_index=i, label=int(y_te[i]), size=[8, 8])


# ---------------------------------------------------------------- dl-08 training curve of InsuranceMLP

def _dl08_curve() -> dict:
    """Replay train_insurance_demo epoch by epoch with the same seed and the same RNG draws.

    The example evaluates through both DataLoaders at epochs 1, 10, 20 and 30, and creating any DataLoader
    iterator draws a base seed from torch's global RNG, shuffled or not. The replay makes the same passes at
    the same epochs, so the batch order, and every printed RMSE, stays identical; the curve's points come
    from the full tensors, which draws nothing.
    """
    import torch
    from torch import nn

    from . import example

    ns = example("deep-learning", "dl-08")
    out = recorded_stdout("dl-08")
    train_loader, test_loader, in_dim = ns["prepare_insurance_dataloaders"](batch_size=32)
    torch.manual_seed(42)
    model = ns["InsuranceMLP"](in_dim=in_dim, hidden_dim=32)
    loss_fn = nn.MSELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=1e-3)

    def rmse(loader) -> float:
        model.eval()
        sq, n = 0.0, 0
        with torch.no_grad():
            for bx, by in loader:
                sq += float(torch.sum((model(bx) - by) ** 2).item())
                n += bx.size(0)
        return math.sqrt(sq / n)

    train_curve, test_curve = [], []
    for epoch in range(1, 31):
        model.train()
        for bx, by in train_loader:
            opt.zero_grad(set_to_none=True)
            loss_fn(model(bx), by).backward()
            opt.step()
        if epoch in (1, 10, 20, 30):
            printed = f"Epoch {epoch:02d} | Train RMSE={rmse(train_loader):.4f} | Test RMSE={rmse(test_loader):.4f}"
            assert printed in out, printed
        model.eval()
        with torch.no_grad():
            for ds, curve in ((train_loader.dataset, train_curve), (test_loader.dataset, test_curve)):
                curve.append(math.sqrt(float(torch.mean((model(ds.X) - ds.y) ** 2).item())))
    y_tr, y_te = train_loader.dataset.y, test_loader.dataset.y
    baseline = math.sqrt(float(torch.mean((y_te - torch.mean(y_tr)) ** 2).item()))
    return {"train": train_curve, "test": test_curve, "baseline": baseline}


@figure(G)
def dl08_curve_fig() -> None:
    """Train and test RMSE of InsuranceMLP after each of 30 epochs."""
    c = _dl08_curve()
    ep = np.arange(1, 31)
    fig, ax = new(3.9, 2.8)
    ax.plot(ep, c["train"], color=BLUE, marker="o", ms=3.5, lw=1.6, label="tập huấn luyện")
    ax.plot(ep, c["test"], color=ORANGE, marker="s", ms=3.5, lw=1.6, label="tập kiểm tra")
    ax.set_xlabel("epoch")
    ax.set_ylabel("RMSE, triệu đồng")
    ax.set_xlim(0, 31)
    ax.set_ylim(0, 13)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    best = int(np.argmin(c["test"]))
    save(fig, G, "dl-train-curve", train=[round(v, 4) for v in c["train"]], test=[round(v, 4) for v in c["test"]],
         best_test_epoch=best + 1, best_test=round(c["test"][best], 4), mean_guess_test_rmse=round(c["baseline"], 4))


# ---------------------------------------------------------------- dl-04 activations and gradient flow

@figure(G)
def dl04_curves_fig() -> None:
    """Four activations and their derivatives, both computed by torch (autograd for the derivative)."""
    import torch
    from torch import nn

    z = torch.linspace(-4, 4, 401, requires_grad=True)
    fns = [("ReLU", nn.ReLU()), ("GELU", nn.GELU()), ("Sigmoid", nn.Sigmoid()), ("Tanh", nn.Tanh())]
    fig, axes = new(3.9, 3.6, nrows=2, ncols=2, sharex=True, sharey=True)
    peaks = {}
    for ax, (name, fn) in zip(axes.flat, fns):
        y = fn(z)
        (d,) = torch.autograd.grad(y.sum(), z)
        zz, yy, dd = z.detach().numpy(), y.detach().numpy(), d.numpy()
        peaks[name] = round(float(dd.max()), 4)
        ax.axhline(0, color="#d9d4ca", lw=0.8)
        ax.axvline(0, color="#d9d4ca", lw=0.8)
        ax.plot(zz, yy, color=BLUE, lw=2, label="hàm")
        ax.plot(zz, dd, color=ORANGE, lw=1.6, ls="--", label="đạo hàm")
        ax.set_title(name, fontsize=10)
        ax.set_xlim(-4, 4)
        ax.set_ylim(-1.2, 2.2)
        ax.grid(False)
    for ax in axes[1]:
        ax.set_xlabel("z", fontsize=9)
    axes[1][0].legend(loc="upper left", fontsize=8, frameon=False)
    assert peaks["Sigmoid"] == 0.25 and peaks["Tanh"] == 1.0
    save(fig, G, "dl-act-curves", derivative_max=peaks)


def _dl04_grad_norms() -> dict:
    """Gradient norm of every Linear layer's weight, with the example's network, seed and loss."""
    import torch
    from torch import nn

    from . import example

    ns = example("deep-learning", "dl-04")
    out = recorded_stdout("dl-04")
    norms = {}
    for name, act in (("Sigmoid", nn.Sigmoid), ("Tanh", nn.Tanh), ("ReLU", nn.ReLU)):
        torch.manual_seed(42)
        x = torch.randn(64, 32)
        net = ns["build_deep_mlp"](act, width=32, depth=6)
        h = x
        for layer in net:
            h = layer(h)
        (h ** 2).mean().backward()
        layer_norms = [float(net[2 * i].weight.grad.norm().item()) for i in range(6)]
        line = f"  {name:<10} | grad_norm tầng 1 = {layer_norms[0]:.4e} | grad_norm tầng 6 = {layer_norms[-1]:.4e}"
        assert line in out, line
        norms[name] = layer_norms
    return norms


@figure(G)
def dl04_grad_fig() -> None:
    """Gradient norm per layer, log scale: with sigmoid the first layer gets almost nothing."""
    norms = _dl04_grad_norms()
    layers = np.arange(1, 7)
    fig, ax = new(3.9, 3.0)
    style_of = {"Sigmoid": (ORANGE, "s", "-"), "Tanh": (MUTED, "^", "--"), "ReLU": (BLUE, "o", "-")}
    for name, vals in norms.items():
        c, m, ls = style_of[name]
        ax.plot(layers, vals, color=c, marker=m, ms=6, lw=1.8, ls=ls, label=name)
    ax.set_yscale("log")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"tầng {i}" for i in layers], fontsize=8.5)
    ax.set_ylabel("độ lớn gradient của trọng số")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    save(fig, G, "dl-act-grad", norms={k: [float(f"{v:.4e}") for v in vs] for k, vs in norms.items()})


# ---------------------------------------------------------------- dl-05 loss against metric, loss shapes

def _dl05_runs() -> dict:
    """Replay demonstrate_double_activation_trap's training, recording loss and val accuracy each epoch."""
    import torch
    import torch.nn.functional as F
    from sklearn.model_selection import train_test_split
    from torch import nn

    from . import example

    ns = example("deep-learning", "dl-05")
    out = recorded_stdout("dl-05")
    rng = np.random.default_rng(42)
    centers = np.array([[2.0, 0.5, -1.0, 0.0], [-1.5, 2.0, 0.5, 1.0], [0.0, -2.0, 1.5, -1.0]], dtype=np.float32)
    X_np = np.vstack([rng.normal(loc=c, scale=0.85, size=(60, 4)).astype(np.float32) for c in centers])
    y_np = np.repeat(np.arange(3, dtype=np.int64), 60)
    X_tr, X_va, y_tr, y_va = train_test_split(X_np, y_np, test_size=0.25, stratify=y_np, random_state=42)
    X_tr_t, y_tr_t, X_va_t, y_va_t = map(torch.from_numpy, (X_tr, y_tr, X_va, y_va))
    runs = {}
    for use_double in (False, True):
        torch.manual_seed(42)
        model = ns["TinyClassifier"](4, 16, 3)
        opt = torch.optim.Adam(model.parameters(), lr=0.05)
        crit = nn.CrossEntropyLoss()
        losses, accs = [], []
        for _ in range(70):
            model.train()
            opt.zero_grad(set_to_none=True)
            o = model(X_tr_t)
            loss = crit(F.softmax(o, dim=-1) if use_double else o, y_tr_t)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
            model.eval()
            with torch.no_grad():
                accs.append(float((model(X_va_t).argmax(dim=1) == y_va_t).float().mean().item()))
        tag = "Double Softmax (sai)" if use_double else "Raw logits (đúng)   "
        line = f"  {tag} | train_loss {losses[0]:.4f} -> {losses[-1]:.4f} | val_acc={accs[-1]:.4f}"
        assert line in out, line
        runs["double" if use_double else "raw"] = {"loss": losses, "acc": accs}
    floor = -math.log(math.e / (math.e + 2))
    assert runs["double"]["loss"][-1] > floor
    return {"runs": runs, "floor": floor, "n_val": int(len(y_va))}


@figure(G)
def dl05_train_fig() -> None:
    """Training loss and validation accuracy per epoch, logits against double softmax."""
    r = _dl05_runs()
    ep = np.arange(1, 71)
    fig, (a1, a2) = new(3.9, 4.0, nrows=2, sharex=True)
    for key, c, m, lab in (("raw", BLUE, "o", "logit vào CrossEntropyLoss"), ("double", ORANGE, "s", "softmax rồi mới vào loss")):
        a1.plot(ep, r["runs"][key]["loss"], color=c, lw=1.8, label=lab)
        a2.plot(ep, np.array(r["runs"][key]["acc"]) * 100, color=c, lw=1.8)
    a1.axhline(r["floor"], color=MUTED, lw=1, ls=":")
    a1.text(70, r["floor"] + 0.05, f"sàn {vn(r['floor'], 3)}", ha="right", fontsize=8.5, color=MUTED)
    a1.set_ylabel("loss huấn luyện", fontsize=9)
    a1.set_ylim(0, 1.45)
    a1.legend(loc="upper right", fontsize=8.5, frameon=False)
    a2.set_ylabel("độ chính xác\ntập kiểm tra, %", fontsize=9)
    a2.set_ylim(0, 105)
    a2.set_xlabel("epoch")
    meta = {k: {"first_loss": round(v["loss"][0], 4), "last_loss": round(v["loss"][-1], 4), "last_acc": round(v["acc"][-1], 4),
                "first_epoch_acc_ge_95": next(i + 1 for i, a in enumerate(v["acc"]) if a >= 0.95)} for k, v in r["runs"].items()}
    save(fig, G, "dl-loss-train", floor=round(r["floor"], 4), n_val=r["n_val"], runs=meta)


@figure(G)
def dl05_shapes_fig() -> None:
    """Regression losses against the residual; cross-entropy against the probability of the true class."""
    import torch
    from torch import nn

    fig, (a1, a2) = new(3.9, 2.6, ncols=2)
    r = torch.linspace(-3, 3, 301)
    zero = torch.zeros_like(r)
    for fn, c, ls, lab in ((nn.MSELoss(reduction="none"), ORANGE, "-", "MSE"), (nn.L1Loss(reduction="none"), BLUE, "-", "L1"),
                           (nn.SmoothL1Loss(reduction="none", beta=1.0), MUTED, "--", "SmoothL1")):
        a1.plot(r.numpy(), fn(r, zero).numpy(), color=c, ls=ls, lw=1.8, label=lab)
    a1.set_xlabel("sai số", fontsize=9)
    a1.set_ylim(0, 4.2)
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, -0.2))
    p = torch.linspace(0.01, 1, 300)
    a2.plot(p.numpy(), (-torch.log(p)).numpy(), color=BLUE, lw=1.8)
    a2.set_xlabel("xác suất cho lớp đúng", fontsize=9)
    a2.set_ylim(0, 4.2)
    a2.set_xlim(0, 1)
    a2.set_title("cross-entropy = −ln p", fontsize=9)
    a1.set_title("hồi quy", fontsize=9)
    save(fig, G, "dl-loss-shapes")


# ---------------------------------------------------------------- dl-07 computation graph with gradients

def _dl07_graph() -> dict:
    """Forward values and gradients of z = w1 x, h = ReLU(z), y_hat = w2 h, L = (y_hat - y)^2, from autograd."""
    import torch

    x, y = torch.tensor(2.0), torch.tensor(7.0)
    w1 = torch.tensor(0.5, requires_grad=True)
    w2 = torch.tensor(3.0, requires_grad=True)
    z = w1 * x
    h = torch.relu(z)
    yh = w2 * h
    L = (yh - y) ** 2
    for t in (z, h, yh):
        t.retain_grad()
    L.backward()
    v = {"z": z.item(), "h": h.item(), "yh": yh.item(), "L": L.item()}
    g = {"yh": yh.grad.item(), "h": h.grad.item(), "z": z.grad.item(), "w1": w1.grad.item(), "w2": w2.grad.item()}
    line = f"Mạng 2 tầng, w1=+0.5: h={v['h']:.1f} | L={v['L']:.1f} | dL/dw1={g['w1']:.1f} | dL/dw2={g['w2']:.1f}"
    assert line in recorded_stdout("dl-07"), line
    return {"values": v, "grads": g}


@figure(G)
def dl07_graph_fig() -> None:
    """The 2-layer chain drawn top to bottom: values flow down (blue), gradients flow up (orange)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    r = _dl07_graph()
    v, g = r["values"], r["grads"]
    fig, ax = new(3.9, 4.9)
    ax.set_xlim(-0.15, 10.2)
    ax.set_ylim(0, 12.4)
    ax.axis("off")

    def box(x0, y0, w, h, text, fc, ec, size=10):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
        ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=size, color=INK)

    def arrow(a, b, color, ls="-"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=color, lw=1.3, ls=ls))

    cx, w, hh = 3.0, 4.1, 1.15
    rows = [  # (y, node text, gradient text)
        (10.6, "$x = 2$", None),
        (8.3, "$z = w_1 x = 1$", r"$\partial L/\partial z = -24$"),
        (6.0, r"$h = \mathrm{ReLU}(z) = 1$", r"$\partial L/\partial h = -24$"),
        (3.7, r"$\hat y = w_2 h = 3$", r"$\partial L/\partial \hat y = -8$"),
        (1.4, r"$L = (\hat y - 7)^2 = 16$", None),
    ]
    for i, (y0, text, grad) in enumerate(rows):
        box(cx, y0, w, hh, text, BLUE_TINT, BLUE, 9.5)
        if grad:
            ax.text(cx + w + 0.2, y0 + hh / 2, grad, ha="left", va="center", fontsize=9, color=ORANGE)
        if i:
            arrow((cx + w / 2, rows[i - 1][0]), (cx + w / 2, y0 + hh + 0.05), BLUE)
    # weights on the left, with their gradients under them
    for y0, label, grad in ((8.3, "$w_1 = 0{,}5$", r"$\partial L/\partial w_1 = -48$"), (3.7, "$w_2 = 3$", r"$\partial L/\partial w_2 = -8$")):
        box(0.0, y0 + 0.05, 2.1, hh - 0.1, label, ORANGE_TINT, ORANGE, 9)
        arrow((2.15, y0 + hh / 2), (cx - 0.05, y0 + hh / 2), MUTED)
        ax.text(1.05, y0 - 0.35, grad, ha="center", va="top", fontsize=8.5, color=ORANGE)
    ax.text(cx + w / 2, 0.55, "xuôi: giá trị (xanh)   ngược: gradient (cam)", ha="center", fontsize=8.5, color=MUTED)
    assert g == {"yh": -8.0, "h": -24.0, "z": -24.0, "w1": -48.0, "w2": -8.0}, g
    save(fig, G, "dl-backprop-graph", values=v, grads=g)


# ---------------------------------------------------------------- dl-09 training loop

_DL09: dict = {}


def _dl09_runs() -> dict:
    """Run the example's debug checks and its 25-epoch loop, checking every printed line against the record.

    main() seeds numpy with default_rng(42) and each function reseeds torch itself, so calling the two functions
    with a fresh default_rng(42) repeats the recorded run; the assertion below proves it.
    """
    if _DL09:
        return _DL09
    import contextlib
    import io

    from . import example

    ns = example("deep-learning", "dl-09")
    out = recorded_stdout("dl-09")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        debug = ns["run_debug_loss_checks"]()
        loop = ns["run_full_training_loop"](np.random.default_rng(ns["SEED"]))
    printed = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    assert len(printed) >= 8, printed
    for ln in printed:
        assert ln in out, ln
    _DL09.update(debug=debug, loop=loop)
    return _DL09


@figure(G)
def dl09_curves_fig() -> None:
    """Train and validation loss per epoch, with the epoch the checkpoint keeps."""
    r = _dl09_runs()["loop"]
    ep = np.arange(1, len(r["train"]) + 1)
    b = int(r["best_epoch"])
    bv = r["val"][b - 1]
    assert b == int(np.argmin(r["val"])) + 1
    fig, ax = new(3.9, 2.8)
    ax.plot(ep, r["train"], color=BLUE, marker="o", ms=3.2, lw=1.5, label="train_loss, đo trong lúc học")
    ax.plot(ep, r["val"], color=ORANGE, marker="s", ms=3.2, lw=1.5, label="val_loss, đo ở eval()")
    ax.axvline(b, color=MUTED, lw=1, ls=":")
    ax.annotate(f"checkpoint: epoch {b}\nval_loss {vn(bv, 4)}", xy=(b, bv), xytext=(b + 2.2, 0.5), fontsize=8.5,
                color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9))
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (cross-entropy)")
    ax.set_xlim(0, len(ep) + 1)
    ax.set_ylim(0, 0.8)
    ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    save(fig, G, "dl-loop-curves", train=[round(v, 4) for v in r["train"]], val=[round(v, 4) for v in r["val"]],
         best_epoch=b, best_val=round(bv, 4))


@figure(G)
def dl09_sanity_fig() -> None:
    """Loss per step on one batch of 8 samples: Adam lr=0.05 learns it, SGD lr=10 blows up."""
    d = _dl09_runs()["debug"]
    ok, bad = d["overfit"], d["bad_lr"]
    fig, (a1, a2) = new(3.9, 4.2, nrows=2)
    a1.plot(np.arange(1, len(ok) + 1), ok, color=BLUE, lw=1.8)
    a1.set_yscale("log")
    a1.set_title("Adam, lr = 0,05: học thuộc được 8 mẫu", fontsize=9.5, loc="left")
    a1.set_ylabel("loss, thang log", fontsize=9)
    a1.set_xlabel("bước", fontsize=9)
    a1.annotate(vn(ok[-1], 4), xy=(len(ok), ok[-1]), xytext=(len(ok) - 14, ok[-1] * 6), fontsize=8.5, color=BLUE)
    a1.set_yticks([1, 0.1, 0.01, 0.001, 0.0001], ["1", "0,1", "0,01", "0,001", "0,0001"])
    a1.set_ylim(0.00008, 2)
    a2.plot(np.arange(1, len(bad) + 1), bad, color=ORANGE, marker="s", ms=4, lw=1.8)
    a2.set_yscale("log")
    a2.set_title("SGD, lr = 10: loss vọt lên", fontsize=9.5, loc="left")
    a2.set_ylabel("loss, thang log", fontsize=9)
    a2.set_xlabel("bước", fontsize=9)
    a2.set_xticks(range(1, len(bad) + 1))
    for i, v in enumerate(bad):
        a2.annotate(vn(v, 2), xy=(i + 1, v), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=INK)
    a2.set_ylim(0.5, max(bad) * 4)
    a2.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    for a in (a1, a2):
        a.yaxis.set_minor_locator(NullLocator())
    fig.tight_layout(h_pad=1.2)
    save(fig, G, "dl-loop-sanity", overfit_first=round(ok[0], 4), overfit_last=round(ok[-1], 4), steps=len(ok),
         bad_lr=[round(v, 2) for v in bad])


# ---------------------------------------------------------------- dl-10 learning rate and optimizers

_DL10: dict = {}


def _dl10_runs() -> dict:
    """Call the example's own functions in main()'s order of random draws and check what they print.

    compare_optimizers draws one dataset from the shared generator before the sweep draws its own; calling
    make_anisotropic_dataset once makes the same draw without training the four optimizers again.
    """
    if _DL10:
        return _DL10
    import contextlib
    import io

    from . import example

    ns = example("deep-learning", "dl-10")
    out = recorded_stdout("dl-10")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        parabola = ns["gd_on_parabola"]()
        valley = ns["valley_paths"]()
        rng = np.random.default_rng(ns["SEED"])
        ns["make_anisotropic_dataset"](rng)
        curves = ns["sweep_lr_and_batch_size"](rng)
    printed = [ln for ln in buf.getvalue().splitlines() if ln.strip() and "Thời gian CPU" not in ln]
    assert len(printed) >= 14, printed
    for ln in printed:
        assert ln in out, ln
    _DL10.update(parabola=parabola, valley=valley, curves=curves)
    return _DL10


@figure(G)
def dl10_curves_fig() -> None:
    """Validation loss after each epoch for three learning rates, same network, data and seed."""
    c = _dl10_runs()["curves"]
    ep = np.arange(1, 21)
    fig, ax = new(3.9, 2.8)
    for lr, colour, marker, lab in ((5e-3, BLUE, "o", "lr = 0,005"), (0.5, ORANGE, "s", "lr = 0,5"), (1e-4, GREEN, "^", "lr = 0,0001")):
        ax.plot(ep, c[lr], color=colour, marker=marker, ms=3.4, lw=1.5, label=lab)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val_loss, thang log")
    ax.set_xlim(0, 21)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 12)
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10], ["0,1", "0,2", "0,5", "1", "2", "5", "10"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    save(fig, G, "dl-lr-curves", **{f"lr_{lr}": [round(v, 4) for v in c[lr]] for lr in c})


@figure(G)
def dl10_parabola_fig() -> None:
    """Gradient descent on f(w) = w² from w = 1 with three learning rates, one panel each."""
    paths = _dl10_runs()["parabola"]
    fig, axes = new(3.9, 1.85, ncols=3, sharey=True)
    titles = {0.05: "lr = 0,05: chậm", 0.4: "lr = 0,4: vừa", 1.1: "lr = 1,1: vọt ra"}
    for ax, lr in zip(axes, (0.05, 0.4, 1.1)):
        path = paths[lr][:4]  # w0 and the three steps the example prints
        lim = 1.9
        w = np.linspace(-lim, lim, 200)
        ax.plot(w, w ** 2, color=MUTED, lw=1.1)
        xs = np.array(path)
        ax.plot(xs, xs ** 2, color=BLUE if lr != 1.1 else ORANGE, lw=1.1)
        ax.scatter(xs, xs ** 2, s=14, color=BLUE if lr != 1.1 else ORANGE, zorder=3)
        ax.scatter([xs[0]], [xs[0] ** 2], s=26, facecolor="white", edgecolor=INK, zorder=4, lw=1)
        ax.set_title(titles[lr], fontsize=8.5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-0.1, 3.3)
        ax.set_xticks([-1, 0, 1])
        ax.set_xlabel("w", fontsize=9)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("f(w) = w²", fontsize=9)
    fig.tight_layout(w_pad=0.6)
    save(fig, G, "dl-lr-parabola", **{f"lr_{lr}": [round(v, 4) for v in p[:4]] for lr, p in paths.items()})


@figure(G)
def dl10_valley_fig() -> None:
    """Paths of torch.optim SGD and SGD with momentum on f(x, y) = (x² + 25y²)/2 for 30 steps."""
    paths = _dl10_runs()["valley"]
    fig, ax = new(3.9, 2.6)
    gx, gy = np.meshgrid(np.linspace(-8.6, 2.2, 300), np.linspace(-1.25, 1.25, 200))
    ax.contour(gx, gy, 0.5 * (gx ** 2 + 25 * gy ** 2), levels=[0.5, 2, 5, 10, 20, 32], colors="#d9d4ca", linewidths=0.8)
    style = {"SGD lr=0.03": (GREEN, "^", "SGD, lr = 0,03"), "SGD lr=0.07": (ORANGE, "s", "SGD, lr = 0,07"),
             "SGD lr=0.03, momentum=0.8": (BLUE, "o", "SGD có momentum = 0,8, lr = 0,03")}
    for name, (colour, marker, lab) in style.items():
        xy = np.array(paths[name])
        ax.plot(xy[:, 0], xy[:, 1], color=colour, marker=marker, ms=2.6, lw=1.1, label=lab)
    ax.scatter([-8], [1], s=30, facecolor="white", edgecolor=INK, zorder=4, lw=1)
    ax.scatter([0], [0], s=40, marker="*", color=INK, zorder=4)
    ax.set_xlabel("x (hướng thoải)")
    ax.set_ylabel("y (hướng dốc)")
    ax.set_xlim(-8.6, 2.2)
    ax.set_ylim(-1.25, 1.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1, fontsize=8, frameon=False)
    ends = {k: [round(v, 3) for v in p[-1]] for k, p in paths.items()}
    save(fig, G, "dl-opt-valley", steps=len(next(iter(paths.values()))) - 1, ends=ends)


# ---------------------------------------------------------------- dl-12 overfitting and regularization

def _dl12_curves() -> dict:
    """Run the example's ablation, which reseeds itself per configuration, and check every printed line."""
    import contextlib
    import io

    from . import example

    ns = example("deep-learning", "dl-12")
    out = recorded_stdout("dl-12")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        curves = ns["run_regularization_ablation"]()
    printed = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    assert len(printed) == 7, printed
    for ln in printed:
        assert ln in out, ln
    return curves


@figure(G)
def dl12_curves_fig() -> None:
    """Train and validation loss per epoch for the three configurations of the ablation."""
    c = _dl12_curves()
    names = [n for n in c if not n.startswith("4 cột")]  # the three runs on all 16 columns
    assert len(names) == 3, names
    titles = ["Không điều chuẩn", "Dropout 0,35 + weight decay 0,05", "BatchNorm + Dropout 0,3 + weight decay + dừng sớm"]
    fig, axes = new(3.9, 5.2, nrows=3, sharex=True, sharey=True)
    for ax, name, title in zip(axes, names, titles):
        tr, va = c[name]["train"], c[name]["val"]
        ep = np.arange(1, len(tr) + 1)
        ax.plot(ep, tr, color=BLUE, lw=1.6, label="train")
        ax.plot(ep, va, color=ORANGE, lw=1.6, ls="--", label="val")
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylim(0, 3)
        ax.set_ylabel("loss", fontsize=9)
        if c[name]["best_epoch"]:
            b = int(c[name]["best_epoch"][0])
            ax.axvline(b, color=MUTED, lw=1, ls=":")
            ax.annotate(f"tốt nhất: epoch {b}\ndừng: epoch {len(tr)}", xy=(len(tr), va[-1]), xytext=(len(tr) + 6, 1.6),
                        fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9))
        else:
            ax.text(90, va[-1] + 0.15, vn(va[-1], 2), ha="right", va="bottom", fontsize=8.5, color=ORANGE)
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2)
    axes[-1].set_xlabel("epoch")
    axes[-1].set_xlim(0, 91)
    fig.tight_layout(h_pad=0.8)
    save(fig, G, "dl-reg-curves", **{f"cfg{i}": {"name": n, "epochs": len(c[n]["train"]), "last_train": round(c[n]["train"][-1], 4),
                                                   "last_val": round(c[n]["val"][-1], 4), "min_val": round(min(c[n]["val"]), 4)}
                                       for i, n in enumerate(names)})


# ---------------------------------------------------------------- dl-14 CNN feature maps

@figure(G)
def dl14_maps_fig() -> None:
    """One test digit through the trained DigitCNN: four channels after conv + ReLU, then after 2x2 max pooling."""
    import contextlib
    import io

    import torch

    from . import example

    ns = example("deep-learning", "dl-14")
    out = recorded_stdout("dl-14")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = ns["train_and_compare_digits"]()
    for ln in (x for x in buf.getvalue().splitlines() if x.strip()):
        assert ln in out, ln
    cnn = r["models"]["DigitCNN"].eval()
    x = torch.from_numpy(r["X_te"][:1])
    with torch.no_grad():
        maps = cnn.features[:3](x)[0].numpy()     # after Conv 3x3 + BatchNorm + ReLU: (16, 8, 8)
        pooled = cnn.features[:4](x)[0].numpy()   # after MaxPool 2x2: (16, 4, 4)
    order = [int(i) for i in np.argsort(-maps.reshape(16, -1).std(axis=1))[:4]]
    fig = new(3.9, 3.6)[0]
    plt_ = fig.add_gridspec(3, 4, height_ratios=[1.15, 1, 0.62], hspace=0.55, wspace=0.12)
    ax0 = fig.add_subplot(plt_[0, 1:3])
    ax0.imshow(r["X_te"][0, 0], cmap="gray", interpolation="nearest", vmin=0, vmax=1)
    ax0.set_title(f"ảnh vào 8×8, nhãn {int(r['y_te'][0])}", fontsize=8.5)
    for j, ch in enumerate(order):
        a = fig.add_subplot(plt_[1, j])
        top = float(maps[ch].max())  # one scale per channel, so a pooled cell reads as the max of its 2x2 block
        a.imshow(maps[ch], cmap="gray", interpolation="nearest", vmin=0, vmax=top)
        a.set_title(f"kênh {ch}", fontsize=8)
        b = fig.add_subplot(plt_[2, j])
        b.imshow(pooled[ch], cmap="gray", interpolation="nearest", vmin=0, vmax=top)
        assert np.allclose(pooled[ch], maps[ch].reshape(4, 2, 4, 2).max(axis=(1, 3)))
    fig.axes[0].remove()  # the empty axes new() created
    for a in fig.axes:
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True)
            sp.set_color("#b8b2a7")
            sp.set_linewidth(0.6)
    fig.text(0.02, 0.47, "sau Conv 3×3\n+ ReLU: 8×8", fontsize=8, color=MUTED, va="center", ha="left", rotation=90)
    fig.text(0.02, 0.14, "MaxPool\n2×2: 4×4", fontsize=8, color=MUTED, va="center", ha="left", rotation=90)
    save(fig, G, "dl-cnn-maps", channels=order, label=int(r["y_te"][0]), maps_shape=list(maps.shape), pooled_shape=list(pooled.shape))


# ---------------------------------------------------------------- dl-15 gradient flow with and without skip connections

@figure(G)
def dl15_gradflow_fig() -> None:
    """First-layer gradient norm against depth, plain stack against residual stack, without and with BatchNorm."""
    from . import example

    ns = example("deep-learning", "dl-15")
    out = recorded_stdout("dl-15")
    depths = [1, 2, 3, 4, 6, 8, 10, 12, 15, 18]
    g = {(bn, res): [ns["stem_grad"](d, res, bn) for d in depths] for bn in (False, True) for res in (False, True)}
    for bn in (False, True):
        for d in (2, 6, 12, 18):
            i = depths.index(d)
            plain, res = ns["fmt_grad"](g[(bn, False)][i]), ns["fmt_grad"](g[(bn, True)][i])
            line = f"    blocks={d:2d} ({2 * d + 2:2d} layers) | PlainNet grad_stem={plain:>7} | ResNet grad_stem={res:>5}"
            assert line in out, line
    fig, (a1, a2) = new(3.9, 4.6, nrows=2, sharex=True)
    for ax, bn, title in ((a1, False, "Không BatchNorm"), (a2, True, "Có BatchNorm")):
        ax.plot(depths, g[(bn, True)], color=BLUE, marker="o", ms=3.5, lw=1.6, label="có đường tắt (ResNet)")
        ax.plot(depths, g[(bn, False)], color=ORANGE, marker="s", ms=3.5, lw=1.6, label="không đường tắt")
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_ylabel("chuẩn gradient\ntầng đầu, thang log", fontsize=8.5)
    a1.set_yticks([1e-18, 1e-12, 1e-6, 1], ["10⁻¹⁸", "10⁻¹²", "10⁻⁶", "1"])
    a1.set_ylim(3e-20, 5)
    a2.set_yticks([0.5, 1, 10, 100], ["0,5", "1", "10", "100"])
    a2.set_ylim(0.3, 300)
    a2.legend(loc="upper left", fontsize=8.5, frameon=False)
    a2.set_xlabel("số khối (mỗi khối 2 tầng Conv)")
    a2.set_xticks([1, 6, 12, 18])
    fig.tight_layout(h_pad=1.0)
    save(fig, G, "dl-res-gradflow", depths=depths,
         **{f"{'bn' if bn else 'nobn'}_{'res' if res else 'plain'}": [float(f"{v:.3g}") for v in vals] for (bn, res), vals in g.items()})


# ---------------------------------------------------------------- dl-16


@figure(G)
def dl16_memory_fig() -> None:
    """How far back a plain RNN reaches: gradient of h_T on x_0 at init, and wins out of 10 seeds on the memory task."""
    import contextlib
    import io

    from . import example

    ns = example("deep-learning", "dl-16")
    out = recorded_stdout("dl-16")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = ns["demonstrate_rnn_memory_decay_and_gather"]()
    for line in buf.getvalue().splitlines():
        if line.strip():
            assert line in out, line
    grad, wins = res["grad"], res["wins"]
    gx, gy = list(grad), [grad[t] for t in grad]
    wx, wy = list(wins), [wins[t] for t in wins]
    fig, (a1, a2) = new(3.9, 4.6, nrows=2, sharex=True)
    a1.plot(gx, gy, color=BLUE, marker="o", ms=3.5, lw=1.6)
    a1.set_yscale("log")
    a1.yaxis.set_minor_locator(NullLocator())
    a1.set_yticks([1e-15, 1e-10, 1e-5, 1], ["10⁻¹⁵", "10⁻¹⁰", "10⁻⁵", "1"])
    a1.set_ylim(3e-17, 5)
    a1.set_title(r"Gradient của $h_T$ theo $x_0$ (mạng mới khởi tạo)", fontsize=9.5, loc="left")
    a1.set_ylabel("độ lớn gradient,\nthang log", fontsize=8.5)
    a2.bar(wx, wy, width=4, color=ORANGE, edgecolor=ORANGE)
    for x, y in zip(wx, wy):
        a2.text(x, y + 0.25, f"{y}", ha="center", va="bottom", fontsize=8.5, color=INK)
    a2.set_ylim(0, 12)
    a2.set_yticks([0, 5, 10])
    a2.set_title(r"Số seed nhớ được dấu của $x_0$ (Val Acc ≥ 0,9)", fontsize=9.5, loc="left")
    a2.set_ylabel("số lần, trên 10 seed", fontsize=8.5)
    a2.set_xlabel("độ dài chuỗi T")
    a2.set_xticks([1, 15, 30, 50, 75])
    fig.tight_layout(h_pad=1.0)
    save(fig, G, "dl-rnn-memory", grad_T=gx, grad=[float(f"{v:.3g}") for v in gy], wins_T=wx, wins=wy)


# ---------------------------------------------------------------- dl-17


@figure(G)
def dl17_gates_fig() -> None:
    """Gradient of h_T on x_0 at init and mean Val Acc on the T=75 memory task, RNN against LSTM and GRU."""
    import contextlib
    import io

    import torch

    from . import example

    ns = example("deep-learning", "dl-17")
    out = recorded_stdout("dl-17")
    buf = io.StringIO()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # same as the example's main()
    try:
        with contextlib.redirect_stdout(buf):
            res = ns["compare_keep_gate_memory"]()
    finally:
        torch.set_num_threads(threads)
    for line in buf.getvalue().splitlines():
        if line.strip():
            assert line in out, line
    names = list(res["grads"])
    style = {
        names[0]: (BLUE, "o", "-"),
        names[1]: (ORANGE, "s", "-"),
        names[2]: (GREEN, "^", "-"),
        names[3]: (MUTED, "D", "--"),
    }
    label = {n: n.replace("b_f=3", r"$b_f = 3$").replace("b_z=3", r"$b_z = 3$") for n in names}
    fig, (a1, a2) = new(3.9, 5.0, nrows=2, height_ratios=[1.35, 1])
    for name in names:
        c, m, ls = style[name]
        a1.plot(res["grad_T"], res["grads"][name], color=c, marker=m, ms=3.5, lw=1.6, ls=ls, label=label[name])
    a1.set_yscale("log")
    a1.yaxis.set_minor_locator(NullLocator())
    a1.set_yticks([1e-20, 1e-15, 1e-10, 1e-5, 1], ["10⁻²⁰", "10⁻¹⁵", "10⁻¹⁰", "10⁻⁵", "1"])
    a1.set_ylim(3e-23, 8)
    a1.set_xticks([1, 25, 50, 75, 100])
    a1.set_xlabel("độ dài chuỗi T")
    a1.set_ylabel("độ lớn gradient,\nthang log", fontsize=8.5)
    a1.set_title(r"Gradient của $h_T$ theo $x_0$ lúc khởi tạo", fontsize=9.5, loc="left")
    a1.legend(loc="lower left", fontsize=7.5, frameon=False)
    ys = list(range(len(names)))[::-1]
    for y, name in zip(ys, names):
        c, _, _ = style[name]
        v = res["accs"][name]
        a2.barh(y, v, height=0.6, color=c)
        a2.text(v + 0.02, y, vn(v, 2), va="center", fontsize=8.5, color=INK)
    a2.axvline(0.5, color=MUTED, lw=1, ls=":")
    a2.text(0.5, len(names) - 0.35, "đoán mò", ha="center", fontsize=7.5, color=MUTED)
    a2.set_yticks(ys, [label[n] for n in names], fontsize=8.5)
    a2.set_xlim(0, 1.12)
    a2.set_ylim(-0.6, len(names) - 0.1)
    a2.set_xticks([0, 0.5, 1], ["0", "0,5", "1"])
    a2.set_xlabel("Val Acc trung bình, 5 seed")
    a2.set_title("Bài nhớ T = 75 sau 100 bước", fontsize=9.5, loc="left")
    fig.tight_layout(h_pad=1.2)
    save(fig, G, "dl-gates-memory", grad_T=list(res["grad_T"]),
         **{f"grad_{i}": [float(f"{v:.3g}") for v in res["grads"][n]] for i, n in enumerate(names)},
         labels=names, acc=[round(res["accs"][n], 4) for n in names])


# ---------------------------------------------------------------- dl-18


@figure(G)
def dl18_scale_fig() -> None:
    """Mean largest softmax weight per row against d_k, with and without dividing by sqrt(d_k)."""
    import contextlib
    import io

    from . import example

    ns = example("deep-learning", "dl-18")
    out = recorded_stdout("dl-18")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = ns["softmax_saturation_by_dk"]()
    for line in buf.getvalue().splitlines():
        if line.strip():
            assert line in out, line
    d = res["d_k"]
    fig, ax = new(3.9, 2.7)
    ax.plot(d, res["raw"], color=ORANGE, marker="s", ms=4, lw=1.6, label="không chia")
    ax.plot(d, res["scaled"], color=BLUE, marker="o", ms=4, lw=1.6, label=r"chia $\sqrt{d_k}$")
    ax.axhline(1 / 8, color=MUTED, lw=1, ls=":")
    ax.text(d[-1], 1 / 8 + 0.03, "chia đều cho 8 key", ha="right", fontsize=7.5, color=MUTED)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(d, [str(v) for v in d])
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,5", "0,75", "1"])
    ax.set_xlabel(r"số chiều $d_k$")
    ax.set_ylabel("trọng số lớn nhất,\ntrung bình mỗi hàng", fontsize=8.5)
    ax.legend(loc="center right", fontsize=8.5, frameon=False)
    fig.tight_layout()
    save(fig, G, "dl-attn-scale", d_k=d, raw=[round(v, 4) for v in res["raw"]], scaled=[round(v, 4) for v in res["scaled"]])


# ---------------------------------------------------------------- dl-19


@figure(G)
def dl19_pe_fig() -> None:
    """Per-class validation accuracy with and without positional encoding, mean over 5 seeds."""
    import contextlib
    import io

    from . import example

    ns = example("deep-learning", "dl-19")
    out = recorded_stdout("dl-19")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = ns["train_transformer_classifier_demo"]()
    for line in buf.getvalue().splitlines():
        if line.strip():
            assert line in out, line
    fig, ax = new(3.9, 2.8)
    x = np.arange(3)
    w = 0.36
    for k, (name, color) in enumerate((("Có PE", BLUE), ("Không PE", ORANGE))):
        vals = res[name]
        ax.bar(x + (k - 0.5) * w, vals, width=w, color=color, label=name)
        for xi, v in zip(x, vals):
            ax.text(xi + (k - 0.5) * w, v + 0.02, vn(v, 2), ha="center", va="bottom", fontsize=8, color=INK)
    ax.axhline(0.5, color=MUTED, lw=1, ls=":")
    ax.set_xticks(x, ["lớp 0\n1 trước 2", "lớp 1\n2 trước 1", "lớp 2\n3 trước 1"], fontsize=8.5)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
    ax.set_ylabel("Val Acc của lớp,\ntrung bình 5 seed", fontsize=8.5)
    ax.legend(loc="upper center", ncol=2, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    save(fig, G, "dl-transformer-pe", classes=[0, 1, 2], **{("pe" if n == "Có PE" else "no_pe"): [round(v, 4) for v in res[n]] for n in res})


# ---------------------------------------------------------------- dl-20

_DL20: dict = {}


def _dl20_run() -> dict:
    """Run the dl-20 project once (cached) and check every printed line against the recorded stdout."""
    if not _DL20:
        import contextlib
        import io

        from . import example

        ns = example("deep-learning", "dl-20")
        out = recorded_stdout("dl-20")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = ns["run_project"]()
        for line in buf.getvalue().splitlines():
            if line.strip():
                assert line in out, line
        _DL20.update(res)
    return _DL20


@figure(G)
def dl20_curves_fig() -> None:
    """Validation accuracy per epoch for BaselineMLP and MiniResNet, with the checkpoint epoch marked."""
    res = _dl20_run()
    fig, ax = new(3.9, 2.8)
    for key, name, color, marker in (("resnet", "MiniResNet", BLUE, "o"), ("mlp", "BaselineMLP", ORANGE, "s")):
        acc = res[key]["history"]["val_acc"]
        ep = list(range(1, len(acc) + 1))
        ax.plot(ep, acc, color=color, marker=marker, ms=3.5, lw=1.6, label=name)
        b = int(res[key]["best_epoch"])
        ax.plot([b], [acc[b - 1]], marker="o", ms=11, mfc="none", mec=INK, mew=1.2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val accuracy")
    ax.set_xticks([1, 4, 8, 12])
    ax.set_ylim(0.55, 1.0)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0], ["0,6", "0,7", "0,8", "0,9", "1"])
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.tight_layout()
    save(fig, G, "dl-project-curves",
         mlp=[round(v, 4) for v in res["mlp"]["history"]["val_acc"]],
         resnet=[round(v, 4) for v in res["resnet"]["history"]["val_acc"]],
         best=[int(res["mlp"]["best_epoch"]), int(res["resnet"]["best_epoch"])])


@figure(G)
def dl20_errors_fig() -> None:
    """The test digits MiniResNet got wrong, with true and predicted labels."""
    res = _dl20_run()
    y, p, imgs = res["test_targets"], res["test_preds"], res["test_images"]
    wrong = [int(i) for i in np.where(y != p)[0]]
    fig, axes = new(3.9, 1.75, ncols=len(wrong))
    for ax, i in zip(axes, wrong):
        ax.imshow(imgs[i], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"thật {y[i]}\nđoán {p[i]}", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(MUTED)
    fig.tight_layout()
    save(fig, G, "dl-project-errors", test_idx=wrong, true=[int(y[i]) for i in wrong], pred=[int(p[i]) for i in wrong])


# ---------------------------------------------------------------- dl-02


@figure(G)
def dl02_xor_fig() -> None:
    """Perceptron regions for AND, OR, XOR, and the two-layer XOR band, all from the dl-02 example."""
    import contextlib
    import io

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from . import example

    ns = example("deep-learning", "dl-02")
    out = recorded_stdout("dl-02")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ns["main"]()
    for line in buf.getvalue().splitlines():
        if line.strip():
            assert line in out, line

    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    gates = {"AND": np.array([0, 0, 0, 1]), "OR": np.array([0, 1, 1, 1]), "XOR": np.array([0, 1, 1, 0])}
    g = np.linspace(-0.5, 1.5, 401)
    gx, gy = np.meshgrid(g, g)
    grid = np.c_[gx.ravel(), gy.ravel()]

    panels = []
    meta = {}
    for name in ("AND", "OR", "XOR"):
        pla = ns["PerceptronScratch"](learning_rate=1.0, max_epochs=20).fit(X, gates[name])
        acc = float(np.mean(pla.predict(X) == gates[name]))
        panels.append((f"{name}, acc {vn(acc, 2)}", pla.predict(grid), gates[name]))
        meta[name] = {"w": pla.w_.tolist(), "b": pla.b_, "acc": acc}
    _, _, two = ns["xor_two_layer"](grid)
    _, _, out4 = ns["xor_two_layer"](X)
    acc4 = float(np.mean(out4 == gates["XOR"]))
    panels.append((f"XOR hai lớp, acc {vn(acc4, 2)}", two, gates["XOR"]))
    meta["XOR_two_layer"] = {"acc": acc4}

    fig, axes = new(3.9, 4.35, nrows=2, ncols=2)
    for ax, (title, pred, y) in zip(axes.ravel(), panels):
        ax.contourf(gx, gy, pred.reshape(gx.shape), levels=[-0.5, 0.5, 1.5], colors=["white", ORANGE_TINT])
        ax.contour(gx, gy, pred.reshape(gx.shape), levels=[0.5], colors=[INK], linewidths=1.2)
        for cls, color, marker in ((0, BLUE, "o"), (1, ORANGE, "s")):
            m = y == cls
            ax.scatter(X[m, 0], X[m, 1], s=70, color=color, marker=marker, edgecolor="white", linewidth=1, zorder=3)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(-0.5, 1.5)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_aspect("equal")
    handles = [
        Line2D([], [], color=BLUE, marker="o", ls="none", ms=7, label="nhãn 0"),
        Line2D([], [], color=ORANGE, marker="s", ls="none", ms=7, label="nhãn 1"),
        Patch(facecolor=ORANGE_TINT, edgecolor="none", label="vùng đoán 1"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, G, "dl-perceptron-xor", **meta)


# ---------------------------------------------------------------- dl-06


@figure(G)
def dl06_geometry_fig() -> None:
    """A grid of inputs and the two batch samples pushed through Linear, ReLU, Linear of the dl-06 example."""
    import contextlib
    import io

    from matplotlib.lines import Line2D

    from . import example

    ns = example("deep-learning", "dl-06")
    out = recorded_stdout("dl-06")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ns["main"]()
    for line in buf.getvalue().splitlines():
        if line.strip():
            assert line in out, line

    X, y, P = ns["X_HAND"], ns["Y_HAND"], ns["HAND_PARAMS"]
    fwd = ns["mlp_forward_scratch"]

    def stages(pts: np.ndarray) -> list[np.ndarray]:
        _, _, c = fwd(pts, P["W1"], P["b1"], P["W2"], P["b2"])
        return [pts, c["Z1"], c["A1"], c["Z2"]]

    ticks = np.linspace(-2.5, 2.5, 11)
    t = np.linspace(-2.5, 2.5, 201)
    lines = [np.c_[np.full_like(t, c), t] for c in ticks] + [np.c_[t, np.full_like(t, c)] for c in ticks]
    grid_stages = [stages(L) for L in lines]
    pt_stages = stages(X)

    titles = [r"đầu vào $X$", r"$Z_1 = XW_1^\top + b_1$", r"$A_1 = \mathrm{ReLU}(Z_1)$", r"logits $Z_2 = A_1W_2^\top + b_2$"]
    labels = [("$x_1$", "$x_2$"), ("nơ-ron 1", "nơ-ron 2"), ("nơ-ron 1", "nơ-ron 2"), ("logit lớp 0", "logit lớp 1")]
    fig, axes = new(3.9, 4.8, nrows=2, ncols=2)
    for k, ax in enumerate(axes.ravel()):
        for gi, gs in enumerate(grid_stages):
            ax.plot(gs[k][:, 0], gs[k][:, 1], color=MUTED, lw=0.5, alpha=0.45 if gi < len(ticks) else 0.25)
        pts = pt_stages[k]
        ax.scatter(pts[0, 0], pts[0, 1], s=60, color=BLUE, marker="o", edgecolor="white", linewidth=1, zorder=4)
        ax.scatter(pts[1, 0], pts[1, 1], s=60, color=ORANGE, marker="s", edgecolor="white", linewidth=1, zorder=4)
        ax.set_title(titles[k], fontsize=10, fontweight="normal")
        ax.set_xlabel(labels[k][0], fontsize=9.5)
        ax.set_ylabel(labels[k][1], fontsize=9.5)
        ax.tick_params(labelsize=9)
        ax.set_aspect("equal", adjustable="datalim")
        ax.axhline(0, color=INK, lw=0.6)
        ax.axvline(0, color=INK, lw=0.6)
    ax = axes[1, 1]
    lo, hi = -1.0, 4.2
    ax.plot([lo, hi], [lo, hi], color=INK, lw=1, ls="--")
    ax.text(-0.9, 3.5, "lớp 1", fontsize=9, color=INK)
    ax.text(2.6, 0.1, "lớp 0", fontsize=9, color=INK)
    handles = [
        Line2D([], [], color=BLUE, marker="o", ls="none", ms=7, label="mẫu 1, nhãn 1"),
        Line2D([], [], color=ORANGE, marker="s", ls="none", ms=7, label="mẫu 2, nhãn 0"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, G, "dl-forward-geometry",
         Z1=np.round(pt_stages[1], 4).tolist(), A1=np.round(pt_stages[2], 4).tolist(), Z2=np.round(pt_stages[3], 4).tolist())


# ---------------------------------------------------------------- dl-11


@figure(G)
def dl11_flow_fig() -> None:
    """Activation std and weight-gradient norm per layer for six initialisations, from the dl-11 example."""
    import contextlib
    import io

    from matplotlib.lines import Line2D

    from . import example

    ns = example("deep-learning", "dl-11")
    out = recorded_stdout("dl-11")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = ns["demonstrate_variance_flow"]()
    for line in buf.getvalue().splitlines():
        if line.strip():
            assert line in out, line

    style = {
        "Tanh, Xavier": (BLUE, "o", "-"),
        "Tanh, std=0.01": (ORANGE, "s", "-"),
        "Tanh, std=1.0": (GREEN, "^", "-"),
        "ReLU, He": (BLUE, "o", "-"),
        "ReLU, std=0.2": (GREEN, "^", "-"),
        "ReLU, Xavier": (MUTED, "D", "--"),
    }
    layers = np.arange(1, 11)
    fig, axes = new(3.9, 4.9, nrows=2, ncols=2, sharey="row", sharex=True)
    for col, act in enumerate(("Tanh", "ReLU")):
        for label, (stds, grads) in res.items():
            if not label.startswith(act):
                continue
            color, marker, ls = style[label]
            for row, vals in enumerate((stds, grads)):
                axes[row, col].plot(layers, vals, color=color, marker=marker, ms=3.5, lw=1.4, ls=ls)
        axes[0, col].set_title(act, fontsize=10, fontweight="normal")
        axes[1, col].set_xlabel("tầng", fontsize=9.5)
        axes[1, col].set_xticks([1, 5, 10])
    for ax in axes.ravel():
        ax.set_yscale("log")
        ax.tick_params(labelsize=8.5)
    axes[0, 0].set_ylabel("std kích hoạt", fontsize=9.5)
    axes[1, 0].set_ylabel("chuẩn gradient W", fontsize=9.5)
    handles = [
        Line2D([], [], color=BLUE, marker="o", ms=5, label="Xavier (tanh), He (ReLU)"),
        Line2D([], [], color=ORANGE, marker="s", ms=5, label="std 0,01"),
        Line2D([], [], color=GREEN, marker="^", ms=5, label="std 1,0 (tanh), 0,2 (ReLU)"),
        Line2D([], [], color=MUTED, marker="D", ms=5, ls="--", label="Xavier với ReLU"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, G, "dl-init-flow", **{
        label: {"log10_std": [round(math.log10(v), 2) for v in s], "log10_grad": [round(math.log10(v), 2) for v in g]}
        for label, (s, g) in res.items()
    })


# ---------------------------------------------------------------- dl-13


@figure(G)
def dl13_running_fig() -> None:
    """running_mean of BatchNorm over 40 batches, and one sample's output under train() and eval(), from dl-13."""
    import contextlib
    import io

    from . import example

    ns = example("deep-learning", "dl-13")
    out = recorded_stdout("dl-13")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        demo = ns["running_mean_demo"]()
        dep = ns["batch_dependence_demo"](demo["bn"])
    for line in buf.getvalue().splitlines():
        if line.strip():
            assert line in out, line

    fig, (a1, a2) = new(3.9, 4.6, nrows=2)
    k = np.arange(1, len(demo["running"]) + 1)
    a1.axhline(5.0, color=MUTED, lw=1, ls="--", label="trung bình thật 5")
    a1.plot(k, demo["batch_means"], color=ORANGE, marker="s", ms=3.5, lw=0, label="trung bình từng batch")
    a1.plot(k, demo["running"], color=BLUE, marker="o", ms=3.5, lw=1.5, label="running_mean")
    a1.set_xlabel("bước huấn luyện", fontsize=9.5)
    a1.set_ylabel("giá trị", fontsize=9.5)
    a1.set_xticks([1, 10, 20, 30, 40])
    a1.set_ylim(0, 7.5)
    a1.legend(loc="lower right", fontsize=8.5, frameon=False)

    b = np.arange(1, len(dep["train"]) + 1)
    a2.axhline(dep["eval"], color=BLUE, lw=1.8, label="eval(): luôn một số")
    a2.plot(b, dep["train"], color=ORANGE, marker="s", ms=4, lw=0, label="train(): đổi theo batch")
    a2.set_xlabel("batch thứ (cùng mẫu x = 6, khác 7 mẫu đi kèm)", fontsize=9)
    a2.set_ylabel("đầu ra BatchNorm của x", fontsize=9.5)
    a2.set_xticks([1, 5, 10, 15, 20])
    a2.legend(loc="upper right", fontsize=8.5, frameon=False)
    a2.set_ylim(min(dep["train"]) - 0.3, max(dep["train"]) + 0.9)
    fig.tight_layout()
    save(fig, G, "dl-batchnorm-running",
         running=[round(v, 3) for v in demo["running"]], eval_out=round(dep["eval"], 3),
         train_out=[round(v, 3) for v in dep["train"]])
