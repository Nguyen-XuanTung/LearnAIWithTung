"""Figures for the python-practical course (fnd-01 to fnd-03, py-04).

Diagrams here show what Python itself does: each one runs the operation it draws and asserts the result
(which objects are shared, what a call returns) before drawing it. Numbers come from the lesson's example
module and are checked against its recorded stdout.
"""

from __future__ import annotations

import copy

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import BLUE, BLUE_TINT, INK, MUTED, ORANGE, ORANGE_TINT, example, figure, new, save, vn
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


# ---------------------------------------------------------------- fnd-03 CSV round trip and groupby

def _roundtrip_facts() -> dict:
    """Run the example's round trip and check the lines the lesson quotes."""
    import pandas as pd

    ns = example("python-practical", "fnd-03")
    out = recorded_stdout("python-practical", "fnd-03")
    back = ns["roundtrip_codes"]()
    csv_codes = back["csv"]["ma_can"].tolist()
    pq_codes = back["parquet"]["ma_can"].tolist()
    is_date = {k: bool(pd.api.types.is_datetime64_any_dtype(v["ngay_ban"])) for k, v in back.items()}
    assert csv_codes == [7, 12] and pq_codes == ["007", "012"]
    assert is_date == {"csv": False, "parquet": True, "csv_typed": True}
    assert f"ma_can sau CSV: {csv_codes}" in out and f"ma_can sau Parquet: {pq_codes}" in out
    assert "ngay_ban còn là ngày? CSV: False | Parquet: True" in out
    return {"csv_codes": csv_codes, "parquet_codes": pq_codes, "is_date": is_date}


@figure(G)
def py_csv_fig() -> None:
    """One table written two ways: CSV keeps only text, Parquet keeps the column types."""
    facts = _roundtrip_facts()
    fig, ax = new(3.9, 3.9)
    ax.set_xlim(-0.2, 10.4)
    ax.set_ylim(0, 10.6)
    ax.axis("off")
    _box(ax, 2.2, 8.4, 5.8, 1.9, "DataFrame\nma_can: '007'   ngay_ban: ngày", BLUE_TINT, BLUE, 9.5)
    _box(ax, 0.0, 4.5, 4.7, 2.1, "codes.csv\n007,2024-03-01\n012,2024-03-15", "#f3f1ec", MUTED, 9)
    _box(ax, 5.5, 4.5, 4.7, 2.1, "codes.parquet\ngiá trị\nvà kiểu từng cột", "#f3f1ec", MUTED, 9)
    _box(ax, 0.0, 0.6, 4.7, 2.1, "read_csv\nma_can: 7\nngay_ban: chuỗi", ORANGE_TINT, ORANGE, 9.5)
    _box(ax, 5.5, 0.6, 4.7, 2.1, "read_parquet\nma_can: '007'\nngay_ban: ngày", BLUE_TINT, BLUE, 9.5)
    _arrow(ax, (3.6, 8.4), (2.35, 6.65))
    _arrow(ax, (6.6, 8.4), (7.85, 6.65))
    _arrow(ax, (2.35, 4.5), (2.35, 2.75), ORANGE)
    _arrow(ax, (7.85, 4.5), (7.85, 2.75), BLUE)
    ax.text(1.05, 7.55, "to_csv", ha="center", fontsize=9, color=MUTED, family="DejaVu Sans Mono")
    ax.text(9.1, 7.55, "to_parquet", ha="center", fontsize=9, color=MUTED, family="DejaVu Sans Mono")
    save(fig, G, "py-csv", **facts)


def _zone_facts() -> dict:
    """Price per m2 of every house by zone, from the example's own cleaning and merge."""
    ns = example("python-practical", "fnd-03")
    out = recorded_stdout("python-practical", "fnd-03")
    df = ns["enrich_housing_with_districts"](ns["load_housing_dataframe"]())
    g = df.groupby("zone")["price_per_m2_million"]
    counts, medians = g.count(), g.median().round(2)
    for zone in counts.index:
        line = next(l for l in out.splitlines() if l.startswith(zone + " "))
        parts = line[len(zone):].split()
        assert int(parts[0]) == counts[zone] and float(parts[-1]) == medians[zone], (zone, parts)
    assert df["zone"].isna().sum() == 0 and len(df) == 600
    order = medians.sort_values().index.tolist()
    return {"order": order, "counts": {z: int(counts[z]) for z in order},
            "medians": {z: float(medians[z]) for z in order},
            "values": {z: df.loc[df["zone"] == z, "price_per_m2_million"].to_numpy() for z in order}}


@figure(G)
def py_zone_fig() -> None:
    """Each dot is one house; the orange tick is the zone median that groupby returns."""
    import numpy as np

    facts = _zone_facts()
    rng = np.random.default_rng(3)
    fig, ax = new(3.9, 4.1)
    for i, zone in enumerate(facts["order"]):
        v = facts["values"][zone]
        ax.scatter(v, i + rng.uniform(-0.2, 0.2, len(v)), s=8, color=BLUE, alpha=0.45, lw=0)
        m = facts["medians"][zone]
        ax.plot([m, m], [i - 0.3, i + 0.3], color=ORANGE, lw=2.6)
        ax.text(m + 2.5, i, vn(m, 1), ha="left", va="center", fontsize=10, color=ORANGE, fontweight="bold",
                bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 0.8})
        ax.text(24, i + 0.3, f"{zone}, {facts['counts'][zone]} căn", ha="left", va="bottom", fontsize=10,
                color=INK)
    ax.set_xlim(22, 182)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.5, len(facts["order"]) - 0.1)
    ax.set_xlabel("giá mỗi m², triệu đồng")
    ax.grid(axis="y", visible=False)
    meta = {k: facts[k] for k in ("order", "counts", "medians")}
    save(fig, G, "py-zone", **meta)
