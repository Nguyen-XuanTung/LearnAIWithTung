"""Figures for the paper-reading track (pap-01..03). Numbers come from each lesson's verified example, loaded with
example(), and are checked against the recorded stdout. The benchmark tables of the examples are made-up practice
tables and the figures say so in their captions; the seed runs are real runs on datasets/telecom_churn.csv."""

from __future__ import annotations

import json

import numpy as np

from . import BLUE, INK, ORANGE, ROOT, example, figure, new, save

G = "pap"


def recorded_stdout(lesson: str) -> str:
    return json.loads((ROOT / "src" / "generated" / "examples" / f"{lesson}.json").read_text(encoding="utf-8"))["stdout"]


def _logreg_test_auc(out: str) -> float:
    """pap-03 prints LogisticRegression's test AUC on the same split in its benchmark table."""
    return float(next(l for l in out.splitlines() if l.startswith("sklearn_LogisticRegression")).split()[1])


def _pad(lo: float, hi: float, frac: float = 0.12) -> tuple[float, float]:
    span = hi - lo
    return lo - frac * span, hi + frac * span


@figure(G)
def pap_truncated_axis_fig() -> None:
    """pap-01: the same two numbers (84.2 and 85.4, std 0.6 and 0.5) drawn on an axis cut at 83 and on an axis from
    0 with error bars, as the example's plot_chart_audit_demo describes them."""
    ns = example("paper-repro", "pap-01")
    a, b, y_min = 84.2, 85.4, 83.0
    stats = ns["analyze_axis_truncation"](a, b, y_min)
    assert str(stats) in recorded_stdout("pap-01")
    fig, axes = new(3.6, 2.4, ncols=2)
    labels = ["Baseline", "Đề xuất"]
    axes[0].bar(labels, [a, b], color=BLUE, width=0.6)
    axes[0].set_ylim(y_min, 86.0)
    axes[0].set_title("cắt trục ở 83", fontsize=9.5)
    axes[1].bar(labels, [a, b], yerr=[0.6, 0.5], capsize=4, color=BLUE, width=0.6, error_kw={"lw": 1, "ecolor": INK})
    axes[1].set_ylim(0, 100)
    axes[1].set_title("trục từ 0, có std", fontsize=9.5)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=9)
        ax.set_ylabel("accuracy (%)", fontsize=9)
    axes[1].set_ylabel("")
    fig.subplots_adjust(wspace=0.45)
    save(fig, G, "pap-truncated-axis", baseline=a, proposed=b, y_min=y_min, **stats)


@figure(G)
def pap_seed_spread_fig() -> None:
    """pap-01: out-of-fold ROC-AUC on telecom_churn.csv for five seeds (42 to 46) of the same two models. The best
    seed sits above the mean by about as much as the gaps a paper table often prints in bold."""
    ns = example("paper-repro", "pap-01")
    aucs = ns["seed_aucs_by_model"]()
    table = ns["measure_multiseed_variance"](aucs).to_string(index=False)
    assert table in recorded_stdout("pap-01")
    names = list(aucs)
    fig, ax = new(3.6, 2.0)
    ys = np.arange(len(names))[::-1]
    for yv, name in zip(ys, names):
        vals = np.array(aucs[name])
        ax.scatter(vals, [yv] * len(vals), color=BLUE, s=34, zorder=3, label="một seed" if yv == ys[0] else None)
        ax.plot([vals.mean()] * 2, [yv - 0.25, yv + 0.25], color=ORANGE, lw=2, zorder=2,
                label="trung bình 5 seed" if yv == ys[0] else None)
        best = vals.max()
        ax.annotate("seed đẹp nhất", (best, yv), xytext=(best, yv + 0.38), fontsize=8.5, color=INK, ha="center",
                    arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.6})
    ax.set_yticks(ys, ["LogReg", "RandomForest"], fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(names) - 0.1)
    ax.set_xlabel("ROC-AUC out-of-fold")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.5, handlelength=1.2)
    save(fig, G, "pap-seed-spread", seeds=list(range(42, 47)), aucs={k: [round(v, 4) for v in vs] for k, vs in aucs.items()})


def _pap02_runs():
    import pandas as pd

    ns = example("paper-repro", "pap-02")
    df = pd.read_csv(ns["DATA_PATH"])
    X = df.drop(columns=["churn"])
    y = df["churn"].to_numpy(dtype=np.int64)
    return ns, X, y


@figure(G)
def pap_baseline_gap_fig() -> None:
    """pap-02: mean 5-fold AUC of the proposed hybrid against LogReg with C = 0.002 (under-tuned) and C = 0.5. Dots,
    not bars, so the cut axis does not exaggerate anything."""
    ns, X, y = _pap02_runs()
    res = ns["compare_unfair_vs_fair_baseline"](X, y)
    assert res.to_string(index=False) in recorded_stdout("pap-02")
    weak, fair, prop = (float(v) for v in res["cv_auc_mean"])
    fig, ax = new(3.6, 1.9)
    labels = ["LogReg C = 0,002", "LogReg C = 0,5", "Mô hình đề xuất"]
    ys = np.array([2, 1, 0])
    ax.scatter([weak, fair], ys[:2], color=BLUE, s=46, zorder=3, label="baseline")
    ax.scatter([prop], ys[2:], color=ORANGE, marker="s", s=46, zorder=3, label="đề xuất")
    for yv, v in zip(ys, (weak, fair, prop)):
        ax.text(v, yv + 0.28, f"{v:.4f}".replace(".", ","), fontsize=8.5, color=INK, ha="center")
    ax.axvline(prop, color="#c8c3b8", lw=0.8, ls="--", zorder=1)
    ax.set_yticks(ys, labels, fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.5, 2.7)
    ax.set_xlim(*_pad(min(weak, fair, prop), max(weak, fair, prop), 0.35))
    ax.set_xlabel("ROC-AUC trung bình 5 fold")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.5, handlelength=1.2)
    save(fig, G, "pap-baseline-gap", weak=weak, fair=fair, proposed=prop,
         gap_vs_weak=round(prop - weak, 4), gap_vs_fair=round(prop - fair, 4))


@figure(G)
def pap_paired_folds_fig() -> None:
    """pap-02: AUC of the tuned LogReg baseline and the full proposed model on each of the same five folds. The
    folds move both models together, so the per-fold difference varies far less than either model's AUC."""
    ns, X, y = _pap02_runs()
    _, _, per_fold, _ = ns["run_ablation_study"](X, y)
    base, full = per_fold["Fair_Tuned_Baseline (Raw LogReg)"], per_fold["Full_Proposed (FE+TE+Hybrid)"]
    out = recorded_stdout("pap-02")
    assert f"AUC từng fold, baseline: {[round(v, 4) for v in base]}" in out
    assert f"AUC từng fold, đầy đủ:   {[round(v, 4) for v in full]}" in out
    x = np.arange(1, 6)
    fig, ax = new(3.6, 2.3)
    ax.plot(x, base, color=BLUE, marker="o", ms=6, lw=1.2, label="LogReg C = 0,5")
    ax.plot(x, full, color=ORANGE, marker="s", ms=6, lw=1.2, label="mô hình đề xuất")
    ax.set_xticks(x, [f"fold {i}" for i in x], fontsize=9)
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(*_pad(min(*base, *full), max(*base, *full)))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.5, handlelength=1.6)
    check = ns["paired_fold_check"](base, full)
    save(fig, G, "pap-paired-folds", baseline=[round(v, 4) for v in base], full=[round(v, 4) for v in full], **check)


@figure(G)
def pap_repro_epochs_fig() -> None:
    """pap-03: test AUC of the two PyTorch networks after every 20 epochs (seed 42, the example's split), against
    LogisticRegression on the same split. The reproduction beats LogReg only in a window of epochs."""
    ns = example("paper-repro", "pap-03")
    out = recorded_stdout("pap-03")
    curves = {}
    for name, cls in (("PlainMLP", "PlainMLP"), ("ResidualGated", "TabularResNetRepro")):
        curve = ns["test_auc_by_epoch"](ns[cls])
        line = f"Test AUC theo epoch, {name}: " + ", ".join(f"{e}: {curve[e]:.4f}" for e in (40, 80, 160, 400))
        assert line in out, line
        curves[name] = curve
    lr_auc = _logreg_test_auc(out)
    fig, ax = new(3.6, 2.5)
    for name, color, marker, label in (("PlainMLP", BLUE, "o", "MLP thường"), ("ResidualGated", ORANGE, "s", "bản tái lập residual")):
        xs = list(curves[name])
        ax.plot(xs, [curves[name][e] for e in xs], color=color, marker=marker, ms=4, lw=1.2, label=label)
    ax.axhline(lr_auc, color=INK, lw=0.9, ls="--")
    ax.text(400, lr_auc + 0.002, f"LogReg {lr_auc:.4f}".replace(".", ","), fontsize=8.5, color=INK, ha="right", va="bottom")
    ax.axvline(80, color="#c8c3b8", lw=0.8, zorder=0)
    vals = [v for c in curves.values() for v in c.values()] + [lr_auc]
    y_lo, y_hi = _pad(min(vals), max(vals))
    ax.text(84, y_lo + 0.002, "80 epoch\ntrong ví dụ", fontsize=8, color=INK, va="bottom")
    ax.set_xlabel("epoch")
    ax.set_ylabel("test AUC")
    ax.set_xlim(0, 410)
    ax.set_ylim(y_lo, y_hi)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.5, handlelength=1.6)
    save(fig, G, "pap-repro-epochs", seed=int(ns["SEED"]), curves={k: {str(e): v for e, v in c.items()} for k, c in curves.items()},
         logreg_test_auc=lr_auc)


@figure(G)
def pap_repro_seeds_fig() -> None:
    """pap-03: test AUC of the two networks for ten PyTorch seeds (0 to 9) on the same split and 80 epochs."""
    ns = example("paper-repro", "pap-03")
    out = recorded_stdout("pap-03")
    spreads = {}
    for name, cls in (("PlainMLP", "PlainMLP"), ("ResidualGated", "TabularResNetRepro")):
        aucs = ns["seed_spread"](ns[cls])
        line = f"10 seed PyTorch, {name}: test AUC từ {min(aucs):.4f} đến {max(aucs):.4f}, trung bình {np.mean(aucs):.4f}"
        assert line in out, line
        spreads[name] = aucs
    fig, ax = new(3.6, 1.9)
    rows = (("ResidualGated", "bản tái lập residual"), ("PlainMLP", "MLP thường"))
    for yv, (name, _) in zip((1, 0), rows):
        ax.scatter(spreads[name], [yv] * len(spreads[name]), color=BLUE, s=30, alpha=0.85, zorder=3,
                   label="một seed PyTorch" if yv == 1 else None)
    ax.axvline(_logreg_test_auc(out), color=INK, lw=0.9, ls="--", label="LogReg, cùng split")
    ax.set_yticks([1, 0], [r[1] for r in rows], fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("test AUC sau 80 epoch")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.5, handlelength=1.4)
    save(fig, G, "pap-repro-seeds", seeds=list(range(10)), aucs=spreads)
