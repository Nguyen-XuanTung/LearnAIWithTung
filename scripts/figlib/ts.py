"""Figures for the time-series and finance course (ts-01 to ts-04).

Every number comes from the lesson's example module run on its dataset, and is checked against the
example's recorded stdout where the example prints it.
"""

from __future__ import annotations

import numpy as np

from . import BLUE, GRID, INK, MUTED, ORANGE, example, figure, new, save, vn
from .ml import recorded_stdout

G = "ts"
DAYS = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]


# ---------------------------------------------------------------- ts-01 lags, rolling, time-series CV

def _ts01():
    ns = example("time-series-finance", "ts-01")
    raw = ns["load_retail_sales"]()
    feat = ns["build_ts_features"](raw, include_leaky_roll=True)
    return ns, raw, feat


@figure(G)
def ts_sales_fig() -> None:
    """Two years of daily sales with the 28-day mean of past days, and the mean by weekday."""
    ns, raw, _ = _ts01()
    out = recorded_stdout("time-series-finance", "ts-01")
    s = raw["sales"]
    assert f"Sales mean: {s.mean():.2f} | std: {s.std():.2f}" in out
    ma = s.shift(1).rolling(28).mean()
    fig, ax = new(3.8, 2.9)
    ax.plot(raw["date"], s, color=BLUE, lw=0.6, alpha=0.75, label="doanh số ngày")
    ax.plot(raw["date"], ma, color=ORANGE, lw=2, label="trung bình 28 ngày trước đó")
    ax.set_ylabel("doanh số", fontsize=12)
    ax.tick_params(labelsize=11)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), fontsize=11, frameon=False, ncol=1,
              handlelength=1.6)
    ax.set_ylim(95, 222)
    years = raw.groupby(raw["date"].dt.year)["sales"].mean()
    save(fig, G, "ts-sales", rows=len(raw), start=str(raw["date"].min().date()), end=str(raw["date"].max().date()),
         year_means={int(k): round(float(v), 1) for k, v in years.items()})

    dow = raw.groupby(raw["date"].dt.dayofweek)["sales"].mean()
    fig, ax = new(3.2, 2.5)
    ax.bar(DAYS, dow.to_numpy(), color=[BLUE] * 4 + [ORANGE] * 3, width=0.62)
    for i, v in enumerate(dow.to_numpy()):
        ax.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=10.5)
    ax.set_ylim(100, 175)
    ax.set_ylabel("doanh số trung bình", fontsize=11)
    ax.tick_params(labelsize=10.5)
    promo = raw.groupby("promo")["sales"].mean()
    save(fig, G, "ts-week", weekday_mean={DAYS[int(k)]: round(float(v), 1) for k, v in dow.items()},
         promo_mean={int(k): round(float(v), 1) for k, v in promo.items()}, promo_share=round(float(raw["promo"].mean()), 3))


@figure(G)
def ts_split_fig() -> None:
    """Which rows each fold trains and validates on: TimeSeriesSplit against shuffled KFold, on the 702 feature rows."""
    from matplotlib.colors import ListedColormap
    from sklearn.model_selection import KFold, TimeSeriesSplit
    ns, _, feat = _ts01()
    out = recorded_stdout("time-series-finance", "ts-01")
    r = ns["demonstrate_ts_leakage"](feat)
    assert f"Clean TimeSeriesSplit RMSE       = {r['clean_tscv_rmse']}" in out
    assert f"Quên .shift(1) trên rolling RMSE = {r['leaky_no_shift_rmse']}" in out
    assert f"Dùng KFold(shuffle=True) RMSE    = {r['leaky_random_kfold_rmse']}" in out
    n = len(feat)
    cmap = ListedColormap(["#f3f1ec", BLUE, ORANGE])
    folds = {}
    for name, splitter in (("time", TimeSeriesSplit(n_splits=5)), ("kfold", KFold(n_splits=5, shuffle=True, random_state=42))):
        grid = np.zeros((5, n))
        info = []
        for k, (tr, va) in enumerate(splitter.split(np.zeros(n))):
            grid[k, tr] = 1
            grid[k, va] = 2
            info.append({"train": int(len(tr)), "valid": int(len(va))})
        folds[name] = info
        fig, ax = new(3.6, 2.1)
        ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.set_yticks(range(5), [f"fold {k + 1}" for k in range(5)], fontsize=10.5)
        ticks = [0, n // 2, n - 1]
        ax.set_xticks(ticks, [f"{feat['date'].iloc[i].month:02d}/{feat['date'].iloc[i].year}" for i in ticks])
        ax.tick_params(labelsize=10)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if name == "time":
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(color=BLUE, label="học"), Patch(color=ORANGE, label="kiểm định"),
                               Patch(color="#f3f1ec", label="chưa dùng")],
                      loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=10, frameon=False)
        save(fig, G, f"ts-split-{name}", folds=info, rows=n,
             rmse=r["clean_tscv_rmse"] if name == "time" else r["leaky_random_kfold_rmse"])
