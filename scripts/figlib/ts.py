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


# ---------------------------------------------------------------- ts-02 classical models and the tree ceiling

_TS02: dict = {}


def _ts02() -> dict:
    """Replays the ts-02 example, then scores SARIMAX and LightGBM at both horizons with the same fitted models."""
    if _TS02:
        return _TS02
    import warnings

    import pandas as pd
    from lightgbm import LGBMRegressor
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    ns = example("time-series-finance", "ts-02")
    out = recorded_stdout("time-series-finance", "ts-02")
    df = ns["load_and_prepare_retail"]()
    r = ns["check_stationarity_and_split"](df, horizon=60)
    assert f"Chuỗi gốc sales   -> ADF stat={r['adf_raw_stat']}, p-value={r['adf_raw_pval']}" in out
    assert f"Sai phân bậc 1    -> ADF stat={r['adf_diff1_stat']}, p-value={r['adf_diff1_pval']}" in out
    tr, te = r["train_df"], r["test_df"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cmp, preds = ns["compare_forecasting_models"](tr, te)
        assert cmp.to_string(index=False) in out
        ex = ["promo", "is_holiday", "temperature_c"]
        fit = SARIMAX(tr["sales"], exog=tr[ex], order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False, maxiter=300)
        assert np.allclose(fit.forecast(len(te), exog=te[ex]).to_numpy(), preds["SARIMAX + exog"])
        full = pd.concat([tr, te]).reset_index(drop=True)
        one = fit.apply(full["sales"], exog=full[ex]).get_prediction(start=len(tr), end=len(full) - 1, dynamic=False)
        sar_1 = one.predicted_mean.to_numpy()
    cols = ["lag_1", "lag_7", "lag_14", "roll_mean_7", "roll_std_7",
            "dayofweek", "is_weekend", "month", "promo", "is_holiday", "temperature_c"]
    lgb = LGBMRegressor(n_estimators=120, learning_rate=0.05, num_leaves=15, random_state=42, verbosity=-1)
    lgb.fit(tr[cols], tr["sales"])
    assert np.allclose(lgb.predict(te[cols]), preds["LightGBM (1-step)"])
    hist = list(tr["sales"].to_numpy())
    rec = []
    for i in range(len(te)):
        row = te.iloc[[i]][cols].astype(float).copy()
        h = np.asarray(hist)
        row["lag_1"], row["lag_7"], row["lag_14"] = h[-1], h[-7], h[-14]
        row["roll_mean_7"], row["roll_std_7"] = h[-7:].mean(), h[-7:].std(ddof=1)
        v = float(lgb.predict(row)[0])
        rec.append(v)
        hist.append(v)
    y = te["sales"].to_numpy()

    def rmse(p):
        return round(float(np.sqrt(np.mean((y - np.asarray(p)) ** 2))), 2)

    horizon = {"sarimax_1": rmse(sar_1), "sarimax_60": rmse(preds["SARIMAX + exog"]),
               "lgbm_1": rmse(preds["LightGBM (1-step)"]), "lgbm_60": rmse(rec)}
    _TS02.update(ns=ns, out=out, df=df, r=r, tr=tr, te=te, cmp=cmp, preds=preds, horizon=horizon,
                 coef={k: round(float(v), 4) for k, v in fit.params.items()})
    return _TS02


def _ts02_trap(ns, seed: int = 42) -> dict:
    """The example's tree-ceiling experiment, step by step, so the figure can draw every prediction."""
    import pandas as pd
    from lightgbm import LGBMRegressor
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(seed)
    n = 220
    t = np.arange(n, dtype=float)
    y = 100.0 + 0.55 * t + 5.0 * np.sin(2.0 * np.pi * t / 7.0) + rng.normal(0.0, 2.0, size=n)
    d = pd.DataFrame({"t": t, "dow": (t % 7).astype(int), "y": y})
    d["lag_1"] = d["y"].shift(1)
    d["lag_7"] = d["y"].shift(7)
    d = d.dropna().reset_index(drop=True)
    tr, te = d.iloc[:-40].copy(), d.iloc[-40:].copy()
    feats = ["t", "dow", "lag_1", "lag_7"]
    raw = LGBMRegressor(n_estimators=120, num_leaves=15, random_state=seed, verbosity=-1).fit(tr[feats], tr["y"]).predict(te[feats])
    ridge = Ridge(alpha=1.0).fit(tr[feats], tr["y"]).predict(te[feats])
    tr["delta_y"] = tr["y"] - tr["lag_1"]
    dm = LGBMRegressor(n_estimators=120, num_leaves=15, random_state=seed, verbosity=-1).fit(tr[["dow", "lag_1", "lag_7"]], tr["delta_y"])
    diff = te["lag_1"].to_numpy() + dm.predict(te[["dow", "lag_1", "lag_7"]])
    rep = ns["demonstrate_tree_trend_trap"]()

    def rmse(p):
        return round(float(np.sqrt(np.mean((te["y"].to_numpy() - p) ** 2))), 4)

    assert rep["lgb_raw_rmse"] == rmse(raw) and rep["ridge_rmse"] == rmse(ridge) and rep["lgb_diff_rmse"] == rmse(diff)
    assert rep["lgb_raw_max"] == round(float(raw.max()), 2) and rep["train_y_max"] == round(float(tr["y"].max()), 2)
    return {"tr": tr, "te": te, "raw": raw, "ridge": ridge, "diff": diff, "rep": rep}


@figure(G)
def ts_trap_fig() -> None:
    """A tree fitted on the level stops at the training ceiling; the same tree fitted on daily changes follows the trend."""
    d = _ts02()
    out = d["out"]
    k = _ts02_trap(d["ns"])
    rep = k["rep"]
    assert f"Train max = {rep['train_y_max']} | Test max = {rep['test_y_max']}" in out
    assert f"pred_max = {rep['lgb_raw_max']} (kẹt trần!), RMSE = {rep['lgb_raw_rmse']}" in out
    tr, te = k["tr"], k["te"]
    fig, ax = new(3.8, 3.1)
    keep = tr["t"] >= 110
    ax.plot(tr["t"][keep], tr["y"][keep], color=MUTED, lw=1, label="thực tế")
    ax.plot(te["t"], te["y"], color=MUTED, lw=1)
    ax.plot(te["t"], k["raw"], color=ORANGE, lw=2.2, label="LightGBM đoán mức y")
    ax.plot(te["t"], k["diff"], color=BLUE, lw=2.2, ls="--", label="LightGBM đoán thay đổi Δy")
    top = rep["train_y_max"]
    ax.axhline(top, color=INK, lw=0.8, ls=":")
    ax.text(111, top + 1.5, f"cao nhất tập học {vn(round(top, 1))}", fontsize=10.5, color=INK)
    ax.axvline(te["t"].iloc[0] - 0.5, color=GRID, lw=1)
    ax.text(te["t"].iloc[0] + 1, 158, "tập kiểm tra", fontsize=10.5, color=MUTED)
    ax.set_xlabel("ngày", fontsize=11.5)
    ax.set_ylabel("giá trị", fontsize=11.5)
    ax.tick_params(labelsize=10.5)
    ax.set_ylim(150, 232)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), fontsize=10.5, frameon=False, ncol=1, handlelength=2)
    save(fig, G, "ts-trap", train_max=rep["train_y_max"], test_max=rep["test_y_max"], raw_max=rep["lgb_raw_max"],
         raw_min=round(float(k["raw"].min()), 2), rmse={"raw": rep["lgb_raw_rmse"], "ridge": rep["ridge_rmse"],
                                                      "diff": rep["lgb_diff_rmse"]},
         test_days=int(len(te)), train_days=int(len(tr)))


@figure(G)
def ts_diff_fig() -> None:
    """The sales series drifts; its first difference hovers around zero. ADF p-values from the example."""
    d = _ts02()
    df, r = d["df"], d["r"]
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from . import ROOT  # noqa: F401
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.8, 3.6), sharex=True)
    a1.plot(df["date"], df["sales"], color=BLUE, lw=0.6)
    a1.set_title(f"doanh số y, ADF p = {vn(r['adf_raw_pval'])}", fontsize=11, loc="left")
    dy = df["sales"].diff()
    a2.plot(df["date"], dy, color=ORANGE, lw=0.6)
    a2.axhline(0, color=INK, lw=0.8)
    a2.set_title("sai phân Δy, ADF p < 0,001", fontsize=11, loc="left")
    for a in (a1, a2):
        a.tick_params(labelsize=10)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color=GRID, lw=0.6)
    a2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1]))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    fig.tight_layout()
    save(fig, G, "ts-diff", adf_raw_p=r["adf_raw_pval"], adf_diff_p=r["adf_diff1_pval"], rows=int(len(df)),
         diff_mean=round(float(dy.mean()), 3), diff_std=round(float(dy.std()), 2))


@figure(G)
def ts_forecast_fig() -> None:
    """The last 60 days: ETS and SARIMAX with promotions, each against the actual sales."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    d = _ts02()
    te, preds, cmp = d["te"], d["preds"], d["cmp"]
    rm = dict(zip(cmp["model"], cmp["test_rmse"]))
    fig, axes = plt.subplots(2, 1, figsize=(3.8, 4.0), sharex=True, sharey=True)
    marks = te["date"][(te["promo"] == 1) | (te["is_holiday"] == 1)]
    for a, key, name in ((axes[0], "ExponentialSmoothing", "ETS"), (axes[1], "SARIMAX + exog", "SARIMAX + exog")):
        for day in marks:
            a.axvspan(day - np.timedelta64(12, "h"), day + np.timedelta64(12, "h"), color="#fde7d6", lw=0)
        a.plot(te["date"], te["sales"], color=INK, lw=1.1, label="thực tế")
        a.plot(te["date"], preds[key], color=BLUE, lw=2, label="dự báo 60 ngày")
        a.set_title(f"{name}: RMSE {vn(round(rm[key], 2))}", fontsize=11, loc="left")
        a.tick_params(labelsize=10)
        a.spines[["top", "right"]].set_visible(False)
    axes[1].xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    from matplotlib.patches import Patch
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h + [Patch(color="#fde7d6")], lab + ["khuyến mãi hoặc lễ"], loc="lower center", ncol=2,
               fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    te_max = float(te["sales"].max())
    save(fig, G, "ts-forecast", horizon_rmse=d["horizon"], sarimax_coef=d["coef"],
         test_max=round(te_max, 2), train_max=round(float(d["tr"]["sales"].max()), 2),
         promo_days=int(te["promo"].sum()), holiday_days=int(te["is_holiday"].sum()),
         ets_max=round(float(np.max(preds["ExponentialSmoothing"])), 2))
