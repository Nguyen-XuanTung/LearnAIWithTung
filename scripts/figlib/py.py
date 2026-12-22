"""Figures for the python-practical course (fnd-01 to fnd-03, py-04).

Diagrams here show what Python itself does: each one runs the operation it draws and asserts the result
(which objects are shared, what a call returns) before drawing it. Numbers come from the lesson's example
module and are checked against its recorded stdout.
"""

from __future__ import annotations

import copy

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import BLUE, BLUE_TINT, INK, MUTED, ORANGE, ORANGE_TINT, example, figure, new, save
from .ml import recorded_stdout

G = "py"


def _box(ax, x, y, w, h, text, fc, ec, size=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.2)


def _arrow(ax, a, b, color=MUTED):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.3))


# ---------------------------------------------------------------- fnd-01 references and copies

def _copy_facts() -> dict:
    """Run the two copies the diagram draws and the mutable default the lesson describes."""
    base = {"lr": 0.01, "epochs": 10, "features": ["area_m2", "bedrooms"]}
    shallow = base.copy()
    shallow["features"].append("distance_km")
    shared = shallow["features"] is base["features"]
    base_after_shallow = list(base["features"])

    base2 = {"lr": 0.01, "epochs": 10, "features": ["area_m2", "bedrooms"]}
    deep = copy.deepcopy(base2)
    deep["epochs"] = 50
    deep["features"].append("distance_km")
    assert shared and base_after_shallow == ["area_m2", "bedrooms", "distance_km"]
    assert deep["features"] is not base2["features"] and base2["features"] == ["area_m2", "bedrooms"]

    def log_bad(v, history=[]):  # noqa: B006 - the trap the lesson shows
        history.append(v)
        return history

    a, b = log_bad(0.56), log_bad(0.49)
    assert a is b and a == [0.56, 0.49]

    ns = example("python-practical", "fnd-01")
    out = recorded_stdout("python-practical", "fnd-01")
    base3 = {"lr": 0.01, "epochs": 10, "features": ["area_m2", "bedrooms"]}
    exp = ns["clone_experiment_config"](base3)
    exp["epochs"] = 50
    exp["features"].append("distance_km")
    assert f"Config gốc giữ nguyên: {base3}" in out and f"Config thí nghiệm mới: {exp}" in out
    return {"shared_after_copy": shared, "base_after_copy": base_after_shallow, "deep_base": base2["features"],
            "deep_exp": deep["features"], "bad_default": a}


@figure(G)
def py_copy_fig() -> None:
    """Two configs after .copy() share one features list; after copy.deepcopy each has its own."""
    facts = _copy_facts()
    fig, ax = new(3.9, 3.3)
    ax.set_xlim(-0.2, 10.4)
    ax.set_ylim(0, 8.8)
    ax.axis("off")
    for x0, title in ((0.0, "base.copy()"), (5.2, "copy.deepcopy(base)")):
        ax.text(x0 + 2.35, 8.3, title, ha="center", fontsize=9.5, fontweight="bold", family="DejaVu Sans Mono")
        _box(ax, x0, 6.0, 2.0, 1.5, "base\nfeatures", BLUE_TINT, BLUE, 10)
        _box(ax, x0 + 2.7, 6.0, 2.0, 1.5, "exp\nfeatures", BLUE_TINT, BLUE, 10)
    # shallow: both point at one list, which now has three items
    _box(ax, 0.35, 1.2, 4.0, 2.6, "area_m2\nbedrooms\ndistance_km", ORANGE_TINT, ORANGE, 10)
    _arrow(ax, (1.0, 6.0), (1.9, 3.85), ORANGE)
    _arrow(ax, (3.7, 6.0), (2.8, 3.85), ORANGE)
    ax.text(2.35, 0.55, "dùng chung", ha="center", fontsize=10.5, color=ORANGE)
    # deep: two lists
    _box(ax, 5.0, 1.2, 2.25, 2.6, "area_m2\nbedrooms", BLUE_TINT, BLUE, 9.5)
    _box(ax, 7.55, 1.2, 2.6, 2.6, "area_m2\nbedrooms\ndistance_km", BLUE_TINT, BLUE, 9.5)
    _arrow(ax, (6.2, 6.0), (6.1, 3.85), BLUE)
    _arrow(ax, (8.9, 6.0), (8.8, 3.85), BLUE)
    ax.text(7.6, 0.55, "tách riêng", ha="center", fontsize=10.5, color=BLUE)
    save(fig, G, "py-copy", **facts)
