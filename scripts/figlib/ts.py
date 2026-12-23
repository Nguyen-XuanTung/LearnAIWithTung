"""Figures for the time-series and finance course (ts-01 to ts-04).

Every number comes from the lesson's example module run on its dataset, and is checked against the
example's recorded stdout where the example prints it.
"""

from __future__ import annotations

import numpy as np

from . import BLUE, GRID, INK, MUTED, ORANGE, ORANGE_TINT, example, figure, new, save, vn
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


# ---------------------------------------------------------------- ts-03 volatility clustering, GARCH and regimes

_TS03: dict = {}


def _ts03() -> dict:
    """Replays the ts-03 example and checks every printed number it reuses against the recorded stdout."""
    if _TS03:
        return _TS03
    ns = example("time-series-finance", "ts-03")
    out = recorded_stdout("time-series-finance", "ts-03")
    df = ns["load_stock_returns"]()
    r = df["return_pct"]
    diag = ns["diagnose_volatility_clustering"](r)
    assert f"ACF(1) lợi suất có dấu r_t = {diag['acf1_signed_ret']} (Ljung-Box p={diag['ljungbox_p_signed']})" in out
    assert f"ACF(1) của r_t^2          = {diag['acf1_sq_ret']} | ACF(5) r_t^2 = {diag['acf5_sq_ret']}" in out
    vol = ns["evaluate_volatility_models"](r.to_numpy(), train_size=560)
    assert vol["table"].to_string(index=False) in out
    assert f"omega={vol['omega']}, alpha={vol['alpha']}, beta={vol['beta']}" in out
    reg = ns["detect_market_regimes"](df, train_size=560)
    assert f"ROC-AUC = {reg['hmm_test_auc']} | Acc = {reg['hmm_test_acc']}" in out
    assert f"Chế độ êm ~ {reg['dur_calm_days']} ngày | Biến động mạnh ~ {reg['dur_highvol_days']} ngày" in out
    _TS03.update(ns=ns, out=out, df=df, r=r, diag=diag, vol=vol, reg=reg)
    return _TS03


def _shade(ax, dates, flags, color) -> None:
    flags = np.asarray(flags)
    start = None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        if (not f or i == len(flags) - 1) and start is not None:
            end = i if f else i - 1
            ax.axvspan(dates.iloc[start] - np.timedelta64(12, "h"), dates.iloc[end] + np.timedelta64(12, "h"), color=color, lw=0)
            start = None


@figure(G)
def ts_vol_fig() -> None:
    """800 days of synthetic returns: big moves come in clusters, which line up with the high-volatility regime."""
    import matplotlib.dates as mdates
    from matplotlib.patches import Patch
    d = _ts03()
    df, r = d["df"], d["r"]
    fig, ax = new(3.8, 2.9)
    _shade(ax, df["date"], df["regime_vol"] == 1, ORANGE_TINT)
    ax.plot(df["date"], r, color=BLUE, lw=0.6)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_ylabel("lợi suất ngày (%)", fontsize=11.5)
    ax.tick_params(labelsize=10.5)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    ax.legend(handles=[Patch(color=ORANGE_TINT, label="giai đoạn biến động mạnh (nhãn của bộ dữ liệu)")],
              loc="upper center", bbox_to_anchor=(0.45, -0.12), fontsize=10, frameon=False)
    reg = df["regime_vol"].to_numpy()
    runs = {0: [], 1: []}
    cur, n = reg[0], 1
    for v in reg[1:]:
        if v == cur:
            n += 1
        else:
            runs[int(cur)].append(n)
            cur, n = v, 1
    runs[int(cur)].append(n)
    std = df.groupby("regime_vol")["return_pct"].std()
    save(fig, G, "ts-vol", rows=int(len(df)), high_share=round(float(reg.mean()), 3),
         run_mean_days={"calm": round(float(np.mean(runs[0])), 1), "high": round(float(np.mean(runs[1])), 1)},
         runs={"calm": len(runs[0]), "high": len(runs[1])},
         std_by_regime={"calm": round(float(std[0]), 2), "high": round(float(std[1]), 2)})


@figure(G)
def ts_acf_fig() -> None:
    """Autocorrelation of returns and of squared returns, lags 1 to 10, with the ±1.96/sqrt(n) band."""
    d = _ts03()
    r = d["r"]
    lags = np.arange(1, 11)
    a = np.array([r.autocorr(int(k)) for k in lags])
    b = np.array([(r ** 2).autocorr(int(k)) for k in lags])
    assert round(float(a[0]), 4) == d["diag"]["acf1_signed_ret"] and round(float(b[0]), 4) == d["diag"]["acf1_sq_ret"]
    band = 1.96 / np.sqrt(len(r))
    fig, ax = new(3.8, 2.8)
    w = 0.38
    ax.axhspan(-band, band, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.bar(lags - w / 2, a, width=w, color=BLUE, label="lợi suất $r_t$", zorder=2)
    ax.bar(lags + w / 2, b, width=w, color=ORANGE, label="bình phương $r_t^2$", zorder=2)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(lags)
    ax.set_xlabel("độ trễ k (ngày)", fontsize=11.5)
    ax.set_ylabel("tự tương quan", fontsize=11.5)
    ax.tick_params(labelsize=10.5)
    ax.set_ylim(min(-0.15, float(min(a.min(), b.min())) - 0.03), max(0.36, float(max(a.max(), b.max())) + 0.04))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=10.5, frameon=False)
    save(fig, G, "ts-acf", acf_r=[round(float(v), 3) for v in a], acf_r2=[round(float(v), 3) for v in b],
         band=round(float(band), 3), n=int(len(r)),
         outside_band_r=[int(k) for k, v in zip(lags, a) if abs(v) > band])


@figure(G)
def ts_garch_fig() -> None:
    """The 240 test days: the size of each day's surprise against GARCH(1,1) sigma and the constant sigma."""
    import matplotlib.dates as mdates
    d = _ts03()
    df, r, vol = d["df"], d["r"].to_numpy(), d["vol"]
    mu = float(np.mean(r[:560]))
    eps = np.abs(r[560:] - mu)
    sig = vol["sigma_garch_te"]
    const = float(np.sqrt(np.var(r[:560] - mu)))
    dates = df["date"].iloc[560:]
    fig, ax = new(3.8, 2.9)
    ax.plot(dates, eps, color=MUTED, lw=0.8, label="độ lớn cú sốc |ε|")
    ax.plot(dates, sig, color=BLUE, lw=2, label="σ của GARCH(1,1)")
    ax.axhline(const, color=INK, lw=1.2, ls="--", label="σ không đổi")
    ax.set_ylabel("%", fontsize=11.5)
    ax.tick_params(labelsize=10.5)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%y"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.12), fontsize=10.5, frameon=False, ncol=1)
    p = vol["persistence"]
    save(fig, G, "ts-garch", sigma_min=round(float(sig.min()), 2), sigma_max=round(float(sig.max()), 2),
         sigma_const=round(const, 2), long_run_var=round(vol["omega"] / (1 - p), 2),
         half_life_days=round(float(np.log(0.5) / np.log(p)), 1),
         train_var=round(float(np.var(r[:560])), 2), test_var=round(float(np.var(r[560:])), 2))


@figure(G)
def ts_regime_fig() -> None:
    """Test days: the GMM's day-by-day probability against the causal Markov filter, over the dataset's regime label."""
    import matplotlib.dates as mdates
    from matplotlib.patches import Patch
    from sklearn.metrics import roc_auc_score
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler
    d = _ts03()
    df, reg = d["df"], d["reg"]
    w = df.copy()
    w["abs_ret"] = w["return_pct"].abs()
    w["log_vol"] = np.log(w["volume"])
    cols = ["abs_ret", "log_vol"]
    sc = StandardScaler().fit(w.iloc[:560][cols])
    Xtr, Xall = sc.transform(w.iloc[:560][cols]), sc.transform(w[cols])
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=42).fit(Xtr)
    lab = gmm.predict(Xtr)
    hi = int(w.iloc[:560].loc[lab == 1, "abs_ret"].mean() > w.iloc[:560].loc[lab == 0, "abs_ret"].mean())
    p_gmm = gmm.predict_proba(Xall[560:])[:, hi]
    y = w["regime_vol"].to_numpy()
    assert round(float(roc_auc_score(y[560:], p_gmm)), 4) == reg["gmm_test_auc"]
    mapped = (lab == hi).astype(int)
    true_t = np.zeros((2, 2))
    for a, b in zip(y[:559], y[1:560]):
        true_t[a, b] += 1
    from scipy.stats import multivariate_normal
    from sklearn.metrics import accuracy_score, f1_score
    order = [1 - hi, hi]

    def smoothed(counts):
        return (counts + 1.0) / (counts.sum(axis=1, keepdims=True) + 2.0)

    def run_filter(trans):
        post = np.zeros((len(Xall), 2))
        init = np.array([np.mean(mapped == 0), np.mean(mapped == 1)])
        for t in range(len(Xall)):
            prior = init if t == 0 else post[t - 1] @ trans
            lik = np.array([multivariate_normal.pdf(Xall[t], mean=gmm.means_[k], cov=gmm.covariances_[k]) for k in order])
            u = prior * np.maximum(lik, 1e-300)
            post[t] = u / u.sum()
        return post[560:, 1]

    gm_counts = np.zeros((2, 2))
    for a, b in zip(mapped[:-1], mapped[1:]):
        gm_counts[a, b] += 1
    assert np.allclose(run_filter(smoothed(gm_counts)), reg["hmm_prob_te"])
    p_true = run_filter(smoothed(true_t))
    yt = y[560:]

    def flips(p):
        return int(np.sum((p[1:] >= 0.5) != (p[:-1] >= 0.5)))

    with_true = {"trans": [[round(float(v), 4) for v in row] for row in smoothed(true_t)],
                 "auc": round(float(roc_auc_score(yt, p_true)), 4), "acc": round(float(accuracy_score(yt, p_true >= 0.5)), 4),
                 "f1": round(float(f1_score(yt, p_true >= 0.5)), 4), "switches": flips(p_true)}
    switches_test = {"gmm": flips(p_gmm), "filter": flips(reg["hmm_prob_te"]), "true": int(np.sum(yt[1:] != yt[:-1]))}
    true_t = true_t / true_t.sum(axis=1, keepdims=True)
    dates = df["date"].iloc[560:]
    fig, ax = new(3.8, 2.9)
    _shade(ax, dates, y[560:] == 1, ORANGE_TINT)
    ax.plot(dates, p_gmm, color=MUTED, lw=0.9, label="GMM từng ngày")
    ax.plot(dates, reg["hmm_prob_te"], color=BLUE, lw=2, label="bộ lọc Markov")
    ax.set_ylabel("P(biến động mạnh)", fontsize=11.5)
    ax.set_ylim(-0.02, 1.02)
    ax.tick_params(labelsize=10.5)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%y"))
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + [Patch(color=ORANGE_TINT)], l + ["nhãn biến động mạnh"], loc="upper center",
              bbox_to_anchor=(0.45, -0.12), fontsize=10.5, frameon=False, ncol=2)
    save(fig, G, "ts-regime", true_trans_train=[[round(float(v), 3) for v in row] for row in true_t],
         true_duration_days={"calm": round(float(1 / (1 - true_t[0, 0])), 1), "high": round(float(1 / (1 - true_t[1, 1])), 1)},
         gmm_label_switches_train=int(np.sum(mapped[1:] != mapped[:-1])),
         true_switches_train=int(np.sum(y[1:560] != y[:559])),
         gmm_high_share_train=round(float(mapped.mean()), 3), true_high_share_train=round(float(y[:560].mean()), 3),
         test_high_share=round(float(y[560:].mean()), 3), filter_with_true_label_transitions=with_true,
         switches_test=switches_test)


# ---------------------------------------------------------------- ts-04 walk-forward, backtest costs and look-ahead traps

_TS04: dict = {}

_SCEN = {
    "Buy & Hold (0 bps)": "Mua và giữ",
    "Clean Signal (0 bps)": "Sạch, 0 bps",
    "Clean Signal (10 bps)": "Sạch, 10 bps",
    "Clean Signal (25 bps)": "Sạch, 25 bps",
    "Clean Expanding Z-score (10 bps)": "Z-score sạch, 10 bps",
    "TRAP 1: Same-bar no shift (10 bps)": "Bẫy 1: cùng phiên",
    "TRAP 2: Full-sample Scaler (10 bps)": "Bẫy 2: chuẩn hóa cả mẫu",
    "TRAP 3: In-sample future grid (10 bps)": "Bẫy 3: chọn trên tương lai",
}


def _ts04() -> dict:
    if _TS04:
        return _TS04
    import pandas as pd
    ns = example("time-series-finance", "ts-04")
    out = recorded_stdout("time-series-finance", "ts-04")
    df = ns["load_stock_data"]()
    wf = ns["run_walk_forward_volatility"](df, initial_train=300, step=50, window=250)
    assert wf.to_string(index=False) in out
    bt = ns["demonstrate_lookahead_bias"](df)
    assert bt.to_string(index=False) in out
    w = df.copy()
    w["sma5"] = w["close"].rolling(5).mean()
    w["sma20"] = w["close"].rolling(20).mean()
    w["vol20"] = w["simple_ret"].rolling(20).std()
    cap = w["vol20"].expanding(min_periods=60).quantile(0.75)
    sig = ((w["sma5"] > w["sma20"]) & (w["vol20"] < cap)).astype(float)
    pos = {"clean": sig.shift(1).fillna(0.0).iloc[60:].to_numpy(), "same_bar": sig.fillna(0.0).iloc[60:].to_numpy()}
    r = w["simple_ret"].iloc[60:].to_numpy()
    m = ns["compute_backtest_metrics"]
    row = bt.set_index("scenario")
    assert m(r, pos["clean"], 10.0)["final_equity"] == row.loc["Clean Signal (10 bps)", "final_equity"]
    assert m(r, pos["same_bar"], 10.0)["final_equity"] == row.loc["TRAP 1: Same-bar no shift (10 bps)", "final_equity"]

    def equity(p, bps):
        turn = np.abs(np.diff(np.concatenate(([0.0], p))))
        return np.cumprod(1.0 + p * r - turn * bps / 1e4)

    grid = {}
    for fast in (3, 5, 8, 12):
        for slow in (15, 20, 30, 50):
            p = (w["close"].rolling(fast).mean() > w["close"].rolling(slow).mean()).astype(float).shift(1).fillna(0.0).iloc[60:].to_numpy()
            grid[(fast, slow)] = p
    half = len(r) // 2
    sh_all = {k: m(r, p, 10.0)["sharpe"] for k, p in grid.items()}
    sh_first = {k: m(r[:half], p[:half], 10.0)["sharpe"] for k, p in grid.items()}
    sh_second = {k: m(r[half:], p[half:], 10.0)["sharpe"] for k, p in grid.items()}
    best_all = max(sh_all, key=sh_all.get)
    best_first = max(sh_first, key=sh_first.get)
    best_second = max(sh_second, key=sh_second.get)
    assert sh_all[best_all] == row.loc["TRAP 3: In-sample future grid (10 bps)", "sharpe"]
    sel = {"grid_size": len(grid), "best_full": list(best_all), "best_full_sharpe": sh_all[best_all],
           "median_full_sharpe": round(float(np.median(list(sh_all.values()))), 3),
           "positive_full": int(sum(v > 0 for v in sh_all.values())),
           "half_days": int(half), "picked_on_first_half": list(best_first), "its_first_half_sharpe": sh_first[best_first],
           "its_second_half_sharpe": sh_second[best_first], "oracle_second_half": list(best_second),
           "oracle_second_half_sharpe": sh_second[best_second],
           "median_first_half_sharpe": round(float(np.median(list(sh_first.values()))), 3),
           "median_second_half_sharpe": round(float(np.median(list(sh_second.values()))), 3),
           "positive_first_half": int(sum(v > 0 for v in sh_first.values())),
           "positive_second_half": int(sum(v > 0 for v in sh_second.values()))}
    _TS04.update(ns=ns, out=out, df=df, wf=wf, bt=bt, r=r, pos=pos, equity=equity, dates=w["date"].iloc[60:], sel=sel)
    return _TS04


@figure(G)
def ts_equity_fig() -> None:
    """The same moving-average rule after 10 bps costs, traded the next day against on the same close."""
    import matplotlib.dates as mdates
    d = _ts04()
    r, pos, eq, dates = d["r"], d["pos"], d["equity"], d["dates"]
    e_clean, e_leak, e_hold = eq(pos["clean"], 10.0), eq(pos["same_bar"], 10.0), np.cumprod(1.0 + r)
    fig, ax = new(3.8, 3.0)
    ax.axhline(1.0, color=GRID, lw=1)
    ax.plot(dates, e_hold, color=MUTED, lw=0.9, label="mua và giữ")
    ax.plot(dates, e_clean, color=BLUE, lw=2, label="vào lệnh phiên sau (sạch)")
    ax.plot(dates, e_leak, color=ORANGE, lw=2, ls="--", label="vào lệnh cùng phiên (bẫy)")
    for e, c in ((e_clean, BLUE), (e_leak, ORANGE)):
        ax.text(dates.iloc[-1], e[-1], f" {e[-1]:.2f}".replace(".", ","), color=c, fontsize=10.5, va="center")
    ax.set_ylabel("giá trị danh mục (bắt đầu = 1)", fontsize=10.5)
    ax.tick_params(labelsize=10.5)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.12), fontsize=10.5, frameon=False, ncol=1)
    turn = np.abs(np.diff(np.concatenate(([0.0], pos["clean"]))))
    save(fig, G, "ts-equity", days=int(len(r)), final={"clean": round(float(e_clean[-1]), 4), "same_bar": round(float(e_leak[-1]), 4),
                                                         "hold": round(float(e_hold[-1]), 4)},
         clean_turnover=round(float(turn.sum()), 1), cost_drag_10bps_pct_per_year=round(float(turn.sum() * 10 / 1e4 * 252 / len(r) * 100), 2),
         same_signal_days=int(np.sum(pos["clean"] == pos["same_bar"])))


@figure(G)
def ts_traps_fig() -> None:
    """Sharpe of every scenario in the example's table: costs push the clean rule down, each trap pushes it up."""
    d = _ts04()
    bt = d["bt"]
    labels = [_SCEN[s] for s in bt["scenario"]]
    vals = bt["sharpe"].to_numpy()
    colors = [MUTED if "Buy" in s else (ORANGE if s.startswith("TRAP") else BLUE) for s in bt["scenario"]]
    fig, ax = new(3.8, 4.4)
    y = np.arange(len(vals))[::-1] * 1.0
    ax.barh(y, vals, color=colors, height=0.34)
    ax.axvline(0, color=INK, lw=0.8)
    # The axis follows the data: from a quarter below the lowest bar (or zero) to room for the top label.
    lo = min(-0.25, float(np.floor(vals.min() * 4) / 4) - 0.25)
    hi = float(np.ceil(vals.max() * 4) / 4) + 0.25
    pad = (hi - lo) * 0.012
    for yi, v, lab in zip(y, vals, labels):
        ax.text(max(v, 0.0) + pad, yi, f"{v:.2f}".replace(".", ",").replace("-", "−"), va="center", ha="left", fontsize=10.5)
        ax.text(lo, yi + 0.45, lab, fontsize=10.5, color=INK, va="center", zorder=3,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    ax.set_yticks([])
    ax.set_ylim(-0.5, y.max() + 0.8)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Sharpe sau chi phí", fontsize=11)
    ax.tick_params(axis="x", labelsize=10.5)
    ax.spines[["left"]].set_visible(False)
    save(fig, G, "ts-traps", sharpe={_SCEN[s]: float(v) for s, v in zip(bt["scenario"], vals)}, selection=d["sel"])


@figure(G)
def ts_walkforward_fig() -> None:
    """Which rows each walk-forward block trains on: expanding history against a sliding 250-day window."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    import matplotlib.pyplot as plt
    d = _ts04()
    df = d["df"]
    n = len(df) - 21
    starts = list(range(300, n, 50))
    cmap = ListedColormap(["#f3f1ec", BLUE, ORANGE])
    fig, axes = plt.subplots(2, 1, figsize=(3.8, 3.4), sharex=True)
    for ax, name in ((axes[0], "mở rộng (expanding)"), (axes[1], "cửa sổ trượt 250 ngày (sliding)")):
        grid = np.zeros((len(starts), n))
        for k, s in enumerate(starts):
            lo = 0 if ax is axes[0] else max(0, s - 250)
            grid[k, lo:s] = 1
            grid[k, s:min(s + 50, n)] = 2
        ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.set_title(name, fontsize=11, loc="left")
        ax.set_yticks([0, len(starts) - 1], ["khối 1", f"khối {len(starts)}"], fontsize=10)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[1].set_xticks([0, 300, n - 1], ["0", "300", str(n)])
    axes[1].set_xlabel("ngày (đã bỏ 21 ngày đầu)", fontsize=10.5)
    axes[1].tick_params(labelsize=10)
    fig.legend(handles=[Patch(color=BLUE, label="học"), Patch(color=ORANGE, label="dự báo")], loc="lower center", ncol=2,
               fontsize=10.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    wf = d["wf"]
    save(fig, G, "ts-walkforward", rows=int(n), blocks=len(starts), first_start=starts[0], last_start=starts[-1],
         last_block_days=int(n - starts[-1]), oos_days=int(n - 300),
         mae={m: float(v) for m, v in zip(wf["method"], wf["oos_mae"])})
