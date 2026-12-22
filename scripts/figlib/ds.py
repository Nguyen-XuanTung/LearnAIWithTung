"""Figures for the data-science course (fnd-04 to fnd-08, ml-02, ml-21, ds-04).

Every number comes from the lesson's example module run on its dataset, and is checked against the
example's recorded stdout where the example prints it.
"""

from __future__ import annotations

import numpy as np

from . import BLUE, GRID, INK, MUTED, ORANGE, example, figure, new, save, vn
from .ml import recorded_stdout

G = "ds"


# ---------------------------------------------------------------- fnd-08 exploratory data analysis

_FND08: dict = {}


def _fnd08() -> dict:
    if _FND08:
        return _FND08
    ns = example("data-science", "fnd-08")
    out = recorded_stdout("data-science", "fnd-08")
    df = ns["load_housing_data"]()
    eda = ns["summarize_housing_eda"](df)
    assert f"Ngoại lai price_billion (1.5*IQR): {eda['price_iqr']}" in out
    assert f"Độ lệch (skewness): price_billion = {eda['skew_price']}" in out
    for col, val in eda["corr_with_price"].items():
        assert f"  {col:<14}: r = {val:+.4f}" in out
    _FND08.update(ns=ns, out=out, df=df, eda=eda)
    return _FND08


def _partial_with_area(df, col: str) -> float:
    """Correlation of col and price after removing the straight-line effect of area from both."""
    d = df[[col, "area_m2", "price_billion"]].dropna()
    X = np.c_[np.ones(len(d)), d["area_m2"].to_numpy()]

    def resid(v):
        b = np.linalg.lstsq(X, v, rcond=None)[0]
        return v - X @ b

    return float(np.corrcoef(resid(d[col].to_numpy(float)), resid(d["price_billion"].to_numpy(float)))[0, 1])


@figure(G)
def eda_bedrooms_fig() -> None:
    """Median price and median area by bedrooms: both climb together, so bedrooms mostly stand in for size."""
    import matplotlib.pyplot as plt
    d = _fnd08()
    df = d["df"]
    g = df.groupby("bedrooms").agg(n=("price_billion", "size"), price=("price_billion", "median"), area=("area_m2", "median"))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.8, 3.8), sharex=True)
    x = g.index.to_numpy()
    a1.bar(x, g["price"], color=BLUE, width=0.6)
    a2.bar(x, g["area"], color=ORANGE, width=0.6)
    for a, col, fmt in ((a1, "price", lambda v: vn(round(v, 1))), (a2, "area", lambda v: f"{v:.0f}")):
        for xi, v in zip(x, g[col]):
            a.text(xi, v * 1.02, fmt(v), ha="center", va="bottom", fontsize=10)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=10.5)
    a1.set_title("giá trung vị (tỷ đồng)", fontsize=11, loc="left")
    a2.set_title("diện tích trung vị (m²)", fontsize=11, loc="left")
    a1.set_ylim(0, g["price"].max() * 1.25)
    a2.set_ylim(0, g["area"].max() * 1.25)
    a2.set_xticks(x, [str(k) for k in x], fontsize=10.5)
    a2.set_xlabel("số phòng ngủ", fontsize=11)
    fig.tight_layout()
    band = df[(df["area_m2"] >= 70) & (df["area_m2"] <= 90)]
    bm = band.groupby("bedrooms")["price_billion"].agg(["size", "median"])
    save(fig, G, "eda-bedrooms", by_bedrooms={int(k): {"n": int(r.n), "price": round(float(r.price), 2), "area": round(float(r.area), 1)}
                                               for k, r in g.iterrows()},
         partial_with_area={c: round(_partial_with_area(df, c), 3) for c in ("bedrooms", "bathrooms", "distance_km", "house_age", "floor")},
         corr_with_area={c: round(float(df[[c, "area_m2"]].corr().iloc[0, 1]), 3) for c in ("bedrooms", "bathrooms", "distance_km", "house_age", "floor")},
         band_70_90={"n": int(len(band)), "corr": round(float(np.corrcoef(band["bedrooms"], band["price_billion"])[0, 1]), 3),
                     "median_by_bedrooms": {int(k): [int(r["size"]), round(float(r["median"]), 2)] for k, r in bm.iterrows()}})


@figure(G)
def eda_hist_fig() -> None:
    """Price histogram with mean, median and the Tukey upper fence."""
    d = _fnd08()
    df, iq = d["df"], d["eda"]["price_iqr"]
    p = df["price_billion"].dropna().to_numpy()
    fig, ax = new(3.8, 2.8)
    ax.hist(p, bins=24, color=BLUE, edgecolor="white", lw=0.6)
    ax.axvline(p.mean(), color=ORANGE, lw=2, ls="--", label=f"trung bình {vn(round(float(p.mean()), 2))}")
    ax.axvline(np.median(p), color=INK, lw=2, label=f"trung vị {vn(round(float(np.median(p)), 2))}")
    ax.axvline(iq["upper_fence"], color=MUTED, lw=1.2, ls=":", label=f"rào trên {vn(round(iq['upper_fence'], 1))}")
    ax.set_xlabel("giá (tỷ đồng)", fontsize=11)
    ax.set_ylabel("số căn", fontsize=11)
    ax.tick_params(labelsize=10.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), fontsize=10.5, frameon=False, ncol=1)
    save(fig, G, "eda-hist", log_skew=round(float(np.log(df["price_billion"]).skew()), 3), mean=round(float(p.mean()), 3), median=round(float(np.median(p)), 3), n=int(len(p)),
         std=round(float(np.std(p, ddof=1)), 3), iqr=iq)


@figure(G)
def eda_scatter_fig() -> None:
    """Area against price; the price outliers sit on the same line as everyone else."""
    d = _fnd08()
    df, iq = d["df"], d["eda"]["price_iqr"]
    out = df["price_billion"] > iq["upper_fence"]
    x, y = df["area_m2"].to_numpy(), df["price_billion"].to_numpy()
    slope, icept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1])
    assert round(r, 4) == d["eda"]["corr_with_price"]["area_m2"]
    fig, ax = new(3.8, 3.0)
    ax.scatter(x[~out], y[~out], s=12, color=BLUE, alpha=0.55, marker="o", lw=0, label="các căn khác")
    ax.scatter(x[out], y[out], s=34, color=ORANGE, marker="s", lw=0, label=f"{int(out.sum())} căn vượt rào trên")
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, slope * xs + icept, color=INK, lw=1.2)
    ax.text(175, slope * 175 + icept - 5.5, f"r = {vn(round(r, 2))}", fontsize=10.5, color=INK)
    ax.set_xlabel("diện tích (m²)", fontsize=11)
    ax.set_ylabel("giá (tỷ đồng)", fontsize=11)
    ax.tick_params(labelsize=10.5)
    ax.legend(loc="upper left", fontsize=10, frameon=False)
    ppm = df["price_billion"] * 1000 / df["area_m2"]
    save(fig, G, "eda-scatter", r=round(r, 4), slope_billion_per_m2=round(float(slope), 4), intercept=round(float(icept), 3),
         outliers=[{"area": float(a), "price": float(p), "district": dd, "ppm2_million": round(float(q), 1)}
                   for a, p, dd, q in zip(df.loc[out, "area_m2"], df.loc[out, "price_billion"], df.loc[out, "district"], ppm[out])],
         ppm2_median_all=round(float(ppm.median()), 1))


@figure(G)
def eda_district_fig() -> None:
    """Price per square metre by district; the districts' typical areas are close, so this is where the gap lives."""
    d = _fnd08()
    df = d["df"].copy()
    df["ppm"] = df["price_billion"] * 1000 / df["area_m2"]
    order = df.groupby("district")["price_billion"].median().sort_values(ascending=False).index.tolist()
    data = [df.loc[df["district"] == k, "ppm"].to_numpy() for k in order]
    fig, ax = new(3.8, 3.0)
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.55, medianprops={"color": INK, "lw": 1.6},
                    flierprops={"marker": "o", "markersize": 3, "markerfacecolor": MUTED, "markeredgecolor": "none"})
    for b in bp["boxes"]:
        b.set_facecolor("#dbe9fa")
        b.set_edgecolor(BLUE)
    names = [k.replace("Quan", "Quận").replace("Binh Thanh", "Bình Thạnh").replace("Thu Duc", "Thủ Đức").replace("Go Vap", "Gò Vấp")
             for k in order]
    ax.set_yticks(range(1, len(order) + 1), names, fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlabel("giá mỗi m² (triệu đồng)", fontsize=11)
    ax.tick_params(axis="x", labelsize=10.5)
    ax.grid(axis="x", color=GRID, lw=0.6)
    s = df.groupby("district").agg(ppm=("ppm", "median"), area=("area_m2", "median"), price=("price_billion", "median"), n=("ppm", "size"))
    save(fig, G, "eda-district", by_district={k: {"ppm2_median": round(float(s.loc[k, "ppm"]), 1), "area_median": round(float(s.loc[k, "area"]), 1),
                                                 "price_median": round(float(s.loc[k, "price"]), 2), "n": int(s.loc[k, "n"])} for k in order})
