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
