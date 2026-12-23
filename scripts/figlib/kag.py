"""Figures for the Kaggle track (kaggle-applied: kag-01..03, ml-26). Numbers come from each lesson's verified example,
loaded with example(), and are checked against the recorded stdout where the lesson prints them."""

from __future__ import annotations

import re

import numpy as np

from . import BLUE, INK, ORANGE, example, figure, new, save, vn

G = "kag"


def recorded_stdout(lesson: str) -> str:
    import json

    from . import ROOT

    return json.loads((ROOT / "src" / "generated" / "examples" / f"{lesson}.json").read_text(encoding="utf-8"))["stdout"]


def _kag01_lgbm():
    ns = example("kaggle-applied", "kag-01")
    _, X_dev, X_test, y_dev, y_test = ns["load_competition_split"]()
    import lightgbm as lgb

    def make():
        return lgb.LGBMClassifier(n_estimators=80, learning_rate=0.05, max_depth=4, num_leaves=15,
                                  min_child_samples=20, random_state=42, n_jobs=2, verbose=-1)

    return ns, X_dev, X_test, y_dev, y_test, make


@figure(G)
def kag_roc_hard_fig() -> None:
    """kag-01: the LightGBM out-of-fold probabilities against the same predictions cut at 0,5. The cut curve has one
    corner, so its area is (1 + TPR - FPR) / 2."""
    from sklearn.metrics import roc_auc_score, roc_curve

    ns, X_dev, X_test, y_dev, _, make = _kag01_lgbm()
    oof = ns["run_stratified_oof"](make, X_dev, y_dev, X_test)["oof_probs"]
    hard = (oof >= 0.5).astype(int)
    auc_p, auc_h = roc_auc_score(y_dev, oof), roc_auc_score(y_dev, hard)
    out = recorded_stdout("kag-01")
    assert f"{auc_h:.4f}" in out and f"{auc_p:.4f}" in out
    pos, neg = y_dev == 1, y_dev == 0
    tp, fp = int((hard[pos] == 1).sum()), int((hard[neg] == 1).sum())
    tpr, fpr = tp / int(pos.sum()), fp / int(neg.sum())
    assert abs((1 + tpr - fpr) / 2 - auc_h) < 1e-12
    wrong = int((hard != y_dev).sum())
    fx, fy, _ = roc_curve(y_dev, oof)
    fig, ax = new(3.4, 3.0)
    ax.plot([0, 1], [0, 1], color="#c8c3b8", lw=1, ls="--")
    ax.plot(fx, fy, color=BLUE, lw=1.8, label=f"xác suất, AUC {auc_p:.2f}".replace(".", ","))
    ax.plot([0, fpr, 1], [0, tpr, 1], color=ORANGE, lw=1.8, marker="s", markersize=6,
            label=f"nhãn 0/1, AUC {auc_h:.2f}".replace(".", ","))
    ax.set_xlabel("tỉ lệ báo nhầm (FPR)")
    ax.set_ylabel("tỉ lệ bắt đúng (TPR)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    save(fig, G, "kag-roc-hard", auc_proba=round(auc_p, 4), auc_hard=round(auc_h, 4), tp=tp, fp=fp,
         positives=int(pos.sum()), negatives=int(neg.sum()), tpr=round(tpr, 4), fpr=round(fpr, 4), wrong=wrong,
         n=len(y_dev))


@figure(G)
def kag_folds_fig() -> None:
    """kag-01: AUC of each of the five folds for LogisticRegression and LightGBM, with the score on the 160-row test
    split. The folds spread more than the gap between the two models."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    ns, X_dev, X_test, y_dev, y_test, make_lgb = _kag01_lgbm()
    makers = {"LogisticRegression": lambda: LogisticRegression(max_iter=1000, random_state=42), "LightGBM": make_lgb}
    out = recorded_stdout("kag-01")
    folds, tests = {}, {}
    for name, make in makers.items():
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        aucs, test_p = [], np.zeros(len(X_test))
        for tr, va in skf.split(X_dev, y_dev):
            pipe = ns["build_model_pipeline"](make()).fit(X_dev.iloc[tr], y_dev[tr])
            aucs.append(float(roc_auc_score(y_dev[va], pipe.predict_proba(X_dev.iloc[va])[:, 1])))
            test_p += pipe.predict_proba(X_test)[:, 1] / 5
        folds[name], tests[name] = aucs, float(roc_auc_score(y_test, test_p))
        line = next(l for l in out.splitlines() if l.startswith(name))
        assert f"fold {np.mean(aucs):.4f}+-{np.std(aucs):.4f}" in line and f"Test Avg AUC={tests[name]:.4f}" in line, line
    fig, ax = new(3.6, 2.4)
    for row, (name, color, marker) in enumerate((("LogisticRegression", BLUE, "o"), ("LightGBM", ORANGE, "s"))):
        y = -row
        ax.scatter(folds[name], [y] * 5, color=color, marker=marker, s=40, zorder=3, label=f"{name}: 5 fold")
        ax.scatter([tests[name]], [y - 0.32], color=color, marker=marker, s=40, facecolors="white", lw=1.5, zorder=3)
        ax.text(tests[name] + 0.005, y - 0.32, "test", va="center", fontsize=9, color=INK)
    ax.set_yticks([0, -1], ["Logistic", "LightGBM"], fontsize=10)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-1.6, 0.5)
    ax.set_xlim(0.70, 0.92)
    ax.set_xlabel("ROC-AUC")
    save(fig, G, "kag-folds", folds={k: [round(v, 4) for v in vs] for k, vs in folds.items()},
         test_auc={k: round(v, 4) for k, v in tests.items()})


@figure(G)
def kag_group_leak_fig() -> None:
    """kag-01: in the group trap every customer appears three times. Share of validation rows whose customer also has a
    row in the training part, fold by fold, for StratifiedKFold and GroupKFold."""
    from sklearn.model_selection import GroupKFold, StratifiedKFold

    ns, X_dev, _, y_dev, _, _ = _kag01_lgbm()
    n_groups = 160
    y_small = y_dev[:n_groups]
    y_grp = np.concatenate([y_small] * 3)
    groups = np.concatenate([np.arange(n_groups)] * 3)
    X_dummy = np.zeros((len(y_grp), 1))
    shares = {}
    for name, split in (("StratifiedKFold", StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_dummy, y_grp)),
                        ("GroupKFold", GroupKFold(n_splits=5).split(X_dummy, y_grp, groups=groups))):
        vals = []
        for tr, va in split:
            seen = set(groups[tr])
            vals.append(float(np.mean([g in seen for g in groups[va]])))
        shares[name] = vals
    assert max(shares["GroupKFold"]) == 0.0
    out = recorded_stdout("kag-01")
    line = next(l for l in out.splitlines() if l.startswith("StratifiedKFold (rò rỉ nhóm)"))
    auc_skf, auc_gkf = (float(x) for x in re.findall(r"AUC=(\d\.\d+)", line))
    fig, ax = new(3.6, 2.4)
    x = np.arange(1, 6)
    ax.bar(x - 0.18, [v * 100 for v in shares["StratifiedKFold"]], width=0.36, color=ORANGE, label=f"StratifiedKFold, AUC {vn(auc_skf)}")
    ax.bar(x + 0.18, [v * 100 for v in shares["GroupKFold"]], width=0.36, color=BLUE, label=f"GroupKFold, AUC {vn(auc_gkf)}")
    ax.set_xticks(x, [f"fold {i}" for i in x], fontsize=9.5)
    for xi in x:
        ax.text(xi + 0.18, 2, "0%", ha="center", va="bottom", fontsize=8.5, color=BLUE)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("dòng kiểm định có\nbản sao trong train", fontsize=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=9)
    save(fig, G, "kag-group-leak", auc={"stratified": auc_skf, "group": auc_gkf}, share_seen={k: [round(v, 4) for v in vs] for k, vs in shares.items()})


def _kag02_split():
    import pandas as pd
    from sklearn.model_selection import train_test_split

    ns = example("kaggle-applied", "kag-02")
    df = pd.read_csv(ns["DATA_PATH"])
    X = df.drop(columns=["churn"])
    y = df["churn"].to_numpy(dtype=np.int64)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=ns["SEED"])
    return ns, X_dev, X_test, y_dev, y_test


@figure(G)
def kag_te_leak_fig() -> None:
    """kag-02: a random code column, unrelated to churn, target encoded on the whole table and inside each fold. Mean
    out-of-fold AUC over 20 draws, for 64, 16, 4 and 2 rows per code: the numbers the example prints."""
    ns, _, _, y_dev, _ = _kag02_split()
    out = recorded_stdout("kag-02")
    rows, whole, fold = [], [], []
    for n_codes in (10, 40, 160, 320):
        a, b = ns["te_leak_demo"](y_dev, n_codes)
        line = f"{len(y_dev) / n_codes:.0f} dòng/mã: cả bảng {a:.3f}, trong fold {b:.3f}"
        assert line in out, line
        rows.append(len(y_dev) / n_codes)
        whole.append(a)
        fold.append(b)
    fig, ax = new(3.6, 2.6)
    ax.axhline(0.5, color="#c8c3b8", lw=1, ls="--")
    ax.text(rows[-1], 0.462, "đoán mò, AUC 0,5", fontsize=9, color=INK, ha="right")
    ax.plot(rows, fold, color=BLUE, marker="o", lw=1.6, label="bảng mã học trong từng fold")
    ax.plot(rows, whole, color=ORANGE, marker="s", lw=1.6, label="bảng mã học trên cả bảng")
    for r, a in zip(rows, whole):
        ax.text(r, a + 0.025, f"{a:.2f}".replace(".", ","), ha="center", fontsize=9, color=ORANGE)
    ax.set_xscale("log", base=2)
    ax.set_xticks(rows, [f"{r:.0f}" for r in rows])
    ax.minorticks_off()
    ax.invert_xaxis()
    ax.set_xlabel("số dòng trung bình mỗi mã")
    ax.set_ylabel("OOF ROC-AUC")
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9)
    save(fig, G, "kag-te-leak", rows_per_code=rows, auc_whole_table=[round(v, 3) for v in whole],
         auc_in_fold=[round(v, 3) for v in fold], repeats=20, smoothing=15.0)


@figure(G)
def kag_blend_fig() -> None:
    """kag-02: out-of-fold LogLoss of w * LogReg_FE + (1 - w) * LGBM_FE as w goes from 0 to 1. The optimiser in the
    example gives XGB_FE weight 0, so the two-model curve holds its minimum."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss, roc_auc_score

    ns, X_dev, X_test, y_dev, _ = _kag02_split()
    seed = ns["SEED"]
    makers = {
        "E03_LogReg_FE": lambda: ns["build_pipeline"](LogisticRegression(max_iter=1000, C=0.5, random_state=seed), use_fe=True),
        "E04_LGBM_FE": lambda: ns["build_pipeline"](lgb.LGBMClassifier(
            n_estimators=70, learning_rate=0.05, max_depth=4, num_leaves=12, min_child_samples=20, subsample=0.85,
            subsample_freq=1, colsample_bytree=0.85, random_state=seed, n_jobs=2, verbose=-1), use_fe=True),
    }
    out = recorded_stdout("kag-02")
    oof = {}
    for name, make in makers.items():
        o, _, auc, ll = ns["run_oof_experiment"](make, X_dev, y_dev, X_test)
        line = next(l for l in out.splitlines() if l.strip().startswith(name))
        assert f"{auc:.4f}" in line and f"{ll:.4f}" in line, line
        oof[name] = o
    w = np.linspace(0, 1, 101)
    loss = np.array([log_loss(y_dev, np.clip(wi * oof["E03_LogReg_FE"] + (1 - wi) * oof["E04_LGBM_FE"], 1e-6, 1 - 1e-6))
                     for wi in w])
    i = int(np.argmin(loss))
    assert f"OOF LogLoss={loss[i]:.4f}" in out
    blend = w[i] * oof["E03_LogReg_FE"] + (1 - w[i]) * oof["E04_LGBM_FE"]
    fig, ax = new(3.6, 2.6)
    ax.plot(w, loss, color=BLUE, lw=1.8)
    ax.scatter([0, 1], [loss[0], loss[-1]], color=BLUE, s=30, zorder=3)
    ax.scatter([w[i]], [loss[i]], color=ORANGE, marker="s", s=40, zorder=4)
    ax.text(0.02, loss[0] - 0.0004, f"chỉ LightGBM\n{loss[0]:.4f}".replace(".", ","), fontsize=9, color=INK, va="top")
    ax.text(0.98, loss[-1] + 0.0010, f"chỉ LogReg\n{loss[-1]:.4f}".replace(".", ","), fontsize=9, color=INK, ha="right")
    ax.text(w[i], loss[i] - 0.0007, f"thấp nhất {loss[i]:.4f}\ntại w = {w[i]:.2f}".replace(".", ","), fontsize=9,
            color=ORANGE, ha="center", va="top")
    ax.set_xlabel("trọng số w của LogReg_FE")
    ax.set_ylabel("OOF LogLoss")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(loss[i] - 0.0035, loss[0] + 0.0012)
    save(fig, G, "kag-blend", w_min=round(float(w[i]), 2), loss_min=round(float(loss[i]), 4),
         loss_lgbm=round(float(loss[0]), 4), loss_logreg=round(float(loss[-1]), 4),
         auc_blend=round(float(roc_auc_score(y_dev, blend)), 4))


def _kag03_housing_oof():
    """kag-03: out-of-fold predictions of Ridge on the raw price and on log1p(price), with the example's preprocessing.
    make_pipe is local to run_housing_rmsle_case, so it is rebuilt here and checked against the printed RMSLE."""
    import pandas as pd
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.metrics import root_mean_squared_log_error
    from sklearn.model_selection import KFold, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    ns = example("kaggle-applied", "kag-03")
    df = pd.read_csv(ns["HOUSE_PATH"])
    X = df.drop(columns=["price_billion"])
    y = df["price_billion"].to_numpy(dtype=np.float64)
    X_dev, _, y_dev, _ = train_test_split(X, y, test_size=0.20, random_state=ns["SEED"])
    num = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat = ["district", "condition"]

    def make(log: bool):
        prep = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)])
        reg = Ridge(alpha=1.0)
        if log:
            reg = TransformedTargetRegressor(regressor=reg, func=np.log1p, inverse_func=np.expm1)
        return Pipeline([("prep", prep), ("reg", reg)])

    out = recorded_stdout("kag-03")
    oof = {}
    for name, log in (("Ridge_raw", False), ("Ridge_log1p", True)):
        o = np.zeros(len(y_dev))
        for tr, va in KFold(n_splits=5, shuffle=True, random_state=ns["SEED"]).split(X_dev):
            o[va] = np.clip(make(log).fit(X_dev.iloc[tr], y_dev[tr]).predict(X_dev.iloc[va]), 0.1, None)
        line = next(l for l in out.splitlines() if l.strip().startswith(name + " "))
        assert f"{root_mean_squared_log_error(y_dev, o):.4f}" in line, line
        oof[name] = o
    return y_dev, oof


@figure(G)
def kag_log_target_fig() -> None:
    """kag-03: predicted against actual price for the 480 development houses, Ridge on the raw price and Ridge on
    log1p(price). The log model bends: too high for cheap and for expensive houses."""
    y, oof = _kag03_housing_oof()
    fig, ax = new(3.6, 3.2)
    hi = 24
    ax.plot([0, hi], [0, hi], color="#c8c3b8", lw=1, ls="--")
    ax.scatter(y, oof["Ridge_raw"], s=9, color=BLUE, marker="o", alpha=0.55, lw=0, label="Ridge trên giá gốc")
    ax.scatter(y, oof["Ridge_log1p"], s=11, color=ORANGE, marker="s", alpha=0.55, lw=0, label="Ridge trên log(1 + giá)")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, 36)
    ax.set_xlabel("giá thật (tỷ đồng)")
    ax.set_ylabel("giá dự đoán (tỷ đồng)")
    ax.text(23.5, 12.0, "đường chéo:\nđoán đúng", fontsize=9, color=INK, ha="right")
    leg = ax.legend(loc="upper left", frameon=False, fontsize=9, markerscale=1.6)
    for h in leg.legend_handles:
        h.set_alpha(1)
    big = y > 15
    sq = {k: np.log1p(v) - np.log1p(y) for k, v in oof.items()}
    sq = {k: v ** 2 for k, v in sq.items()}
    save(fig, G, "kag-log-target", n=len(y), houses_over_15=int(big.sum()),
         log_max_over=round(float((oof["Ridge_log1p"] - y).max()), 2),
         raw_max_abs=round(float(np.abs(oof["Ridge_raw"] - y).max()), 2),
         log_preds_over_15=sorted(round(float(v), 1) for v in oof["Ridge_log1p"][big]),
         log_sq_share_over_15=round(float(sq["Ridge_log1p"][big].sum() / sq["Ridge_log1p"].sum()), 3),
         rmsle_without_over_15={k: round(float(np.sqrt(v[~big].mean())), 4) for k, v in sq.items()},
         mean_bias_under_3={k: round(float((v - y)[y < 3].mean()), 2) for k, v in oof.items()},
         n_under_3=int((y < 3).sum()))


@figure(G)
def kag_tscv_fig() -> None:
    """kag-03: the five TimeSeriesSplit folds on the 612 development days and the 90 locked test days, from the
    example's own feature table (28 first days dropped for the lags)."""
    import pandas as pd
    from sklearn.model_selection import TimeSeriesSplit

    ns = example("kaggle-applied", "kag-03")
    feat = ns["build_causal_sales_features"](pd.read_csv(ns["SALES_PATH"]))
    n_dev = len(feat) - 90
    folds = [(len(tr), len(va)) for tr, va in TimeSeriesSplit(n_splits=5).split(np.zeros(n_dev))]
    assert len(feat) == 702 and folds[0] == (102, 102)
    fig, ax = new(3.6, 2.5)
    for i, (n_tr, n_va) in enumerate(folds):
        y = len(folds) - i
        ax.barh(y, n_tr, left=0, height=0.6, color=BLUE, label="học" if i == 0 else None)
        ax.barh(y, n_va, left=n_tr, height=0.6, color=ORANGE, label="kiểm định" if i == 0 else None)
        ax.text(n_tr + n_va + 8, y, f"{n_tr} + {n_va}", va="center", fontsize=8.5, color=INK)
    ax.barh(0, 90, left=n_dev, height=0.6, color="#8f8a80", label="test khóa lại, 90 ngày")
    ax.set_yticks(range(0, 6), ["test"] + [f"fold {i}" for i in range(5, 0, -1)], fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, len(feat) + 10)
    ax.set_xlabel("ngày, theo thứ tự thời gian")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.5, handlelength=1.2,
              columnspacing=0.8)
    save(fig, G, "kag-tscv", rows=len(feat), dev=n_dev, test=90, folds=[list(f) for f in folds])


def _ml26_tuned_oof():
    """ml-26: the Optuna-tuned LightGBM of the example, its out-of-fold probabilities on the 4,000 development
    transactions and the 200 candidate thresholds find_cost_optimal_threshold scans."""
    from sklearn.metrics import precision_recall_curve
    from sklearn.model_selection import train_test_split

    ns = example("kaggle-applied", "ml-26")
    df = ns["generate_fraud_transactions"](n_samples=5000, seed=ns["SEED"])
    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"].to_numpy()
    X_dev, _, y_dev, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=ns["SEED"])
    params, best_ap = ns["tune_lightgbm_with_optuna"](X_dev, y_dev, n_trials=8)
    oof = ns["compute_oof_probabilities"](lambda: ns["build_lgbm_pipeline"](params), X_dev, y_dev)
    opt = ns["find_cost_optimal_threshold"](y_dev, oof)
    out = recorded_stdout("ml-26")
    assert f"OOF PR-AUC={best_ap:.4f}" in out and f"tau*={opt['threshold']:.4f}" in out
    assert f"Cost=${opt['cost']:.0f} | Savings=${opt['savings']:.0f}" in out
    _, _, th = precision_recall_curve(y_dev, oof)
    cand = th if len(th) <= 200 else np.quantile(th, np.linspace(0.0, 1.0, 200))
    return ns, y_dev, oof, opt, cand


@figure(G)
def kag_fraud_cost_fig() -> None:
    """ml-26: total cost on the development set (assumed 200 USD a missed fraud, 10 USD a blocked legitimate
    transaction) at each threshold the example scans, for the tuned LightGBM."""
    ns, y, oof, opt, cand = _ml26_tuned_oof()
    c_fn, c_fp = ns["COST_FN"], ns["COST_FP"]

    def cost(t: float) -> tuple[int, int, float]:
        flag = oof >= t
        fn, fp = int(((y == 1) & ~flag).sum()), int(((y == 0) & flag).sum())
        return fn, fp, fn * c_fn + fp * c_fp

    costs = np.array([cost(t)[2] for t in cand])
    keep = cand >= 0.004
    no_model = float((y == 1).sum() * c_fn)
    theory = c_fp / (c_fp + c_fn)
    fn05, fp05, c05 = cost(0.5)
    fnt, fpt, ct = cost(theory)
    grid = np.unique(oof)
    gcost = np.array([cost(t)[2] for t in grid])
    def usd(v: float) -> str:
        return f"{v:,.0f}".replace(",", ".")

    fig, ax = new(3.6, 2.7)
    ax.axhline(no_model, color="#c8c3b8", lw=1, ls="--")
    ax.text(0.012, no_model + 250, f"không chặn gì: {usd(no_model)}", fontsize=8.5, color=INK, ha="left")
    ax.plot(cand[keep], costs[keep], color=BLUE, lw=1.6)
    ax.scatter([opt["threshold"]], [opt["cost"]], color=ORANGE, marker="s", s=40, zorder=4)
    ax.text(opt["threshold"], opt["cost"] - 700, f"ngưỡng {opt['threshold']:.3f}".replace(".", ",") + f"\n{usd(opt['cost'])} USD",
            fontsize=9, color=ORANGE, ha="center", va="top")
    ax.scatter([0.5], [c05], color=BLUE, s=30, zorder=4)
    ax.text(0.42, c05 - 500, f"ngưỡng 0,5\n{usd(c05)} USD", fontsize=9, color=INK, ha="right", va="top")
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.03, 0.1, 0.3, 1], ["0,01", "0,03", "0,1", "0,3", "1"])
    ax.minorticks_off()
    ax.set_xlim(0.004, 1.05)
    ax.set_ylim(0, 13000)
    ax.set_yticks([0, 4000, 8000, 12000], ["0", "4.000", "8.000", "12.000"])
    ax.set_xlabel("ngưỡng chặn (thang log)")
    ax.set_ylabel("tổng chi phí (USD)")
    save(fig, G, "kag-fraud-cost", tau_star=round(opt["threshold"], 4), cost_star=opt["cost"], no_model=no_model,
         at_05={"fn": fn05, "fp": fp05, "cost": c05}, theory=round(theory, 4), at_theory={"fn": fnt, "fp": fpt, "cost": ct},
         full_grid_min={"threshold": round(float(grid[gcost.argmin()]), 4), "cost": float(gcost.min())},
         candidates=len(cand), cost_fn=c_fn, cost_fp=c_fp)


@figure(G)
def kag_fraud_savings_fig() -> None:
    """ml-26: savings against blocking nothing, out of fold at each model's own cost-optimal threshold, read from the
    example's printed table."""
    import re

    out = recorded_stdout("ml-26")
    names = [("LogReg Baseline", "LogReg gốc"), ("LogReg + FE/TE", "LogReg + FE"),
             ("LGBM scale_pos_w", "LGBM trọng số"), ("LightGBM + FE/TE", "LGBM + FE"),
             ("Ngưỡng tối ưu OOF", "LGBM tinh chỉnh")]
    vals = []
    for key, _ in names:
        line = next(l for l in out.splitlines() if l.startswith(key))
        vals.append(int(re.search(r"Savings=\$(\d+)", line).group(1)))
    fig, ax = new(3.4, 2.4)
    ys = np.arange(len(names))[::-1]
    ax.barh(ys, vals, color=BLUE, height=0.6)
    for yv, v in zip(ys, vals):
        ax.text(v + 120, yv, f"{v:,}".replace(",", "."), va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, [lab for _, lab in names], fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 11600)
    ax.set_xticks([0, 4000, 8000, 11600], ["0", "4.000", "8.000", "11.600"])
    ax.set_xlabel("tiết kiệm (USD)")
    save(fig, G, "kag-fraud-savings", savings={k: v for (k, _), v in zip(names, vals)}, max_possible=11600)
