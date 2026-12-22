"""Figures for the data-science course (fnd-04 to fnd-08, ml-02, ml-21, ds-04).

Every number comes from the lesson's example module run on its dataset, and is checked against the
example's recorded stdout where the example prints it.
"""

from __future__ import annotations

import numpy as np

from . import BLUE, BLUE_TINT, GREEN, GRID, INK, MUTED, ORANGE, example, figure, new, save, vn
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


# ---------------------------------------------------------------- ml-02 cleaning, encoding, scaling, leakage

_ML02: dict = {}


def _ml02() -> dict:
    if _ML02:
        return _ML02
    ns = example("data-science", "ml-02")
    out = recorded_stdout("data-science", "ml-02")
    house = ns["load_csv_portable"](ns["HOUSING_PATH"], ns["HOUSING_URL"])
    res = ns["run_scaling_and_leakage_demo"](house)
    assert f"Leaky accuracy = {res['acc_noise_leaky']} vs Clean accuracy = {res['acc_noise_clean']}" in out
    assert f"không scale = {res['rmse_knn_raw']} vs có StandardScaler = {res['rmse_knn_scaled']}" in out
    _ML02.update(ns=ns, out=out, house=house, res=res)
    return _ML02


def _ml02_duplicates() -> dict:
    """Duplicate structure of product_reviews_vi.csv, and what an 80/20 split before deduplication does."""
    from sklearn.model_selection import train_test_split
    d = _ml02()
    ns = d["ns"]
    rev = ns["load_csv_portable"](ns["REVIEWS_PATH"], ns["REVIEWS_URL"])
    _, st = ns["clean_schema_and_duplicates"](rev, subset_cols=["text", "rating"])
    assert f"product_reviews_vi (trùng lặp theo text+rating): {st}" in d["out"]
    copies = rev.groupby(["text", "rating"]).size()
    tr, te = train_test_split(rev, test_size=0.2, random_state=42)
    seen = set(zip(tr["text"], tr["rating"]))
    vals, cnt = np.unique(copies.to_numpy(), return_counts=True)
    return {"rows": int(len(rev)), "unique": int(len(copies)), "copies_hist": {int(v): int(c) for v, c in zip(vals, cnt)},
            "split_before_dedup": {"test_rows": int(len(te)), "with_twin_in_train": int(sum(k in seen for k in zip(te["text"], te["rating"])))}}


def _noise_selection_run(seed: int) -> tuple[float, float]:
    """The example's noise experiment with its seed replaced: 120 rows, 400 noise columns, top 10 by |corr|."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(120, 400))
    y = rng.integers(0, 2, size=120)

    def top10(Xa, ya):
        Xc, yc = Xa - Xa.mean(axis=0), ya - ya.mean()
        c = np.abs((Xc.T @ yc) / (np.linalg.norm(Xc, axis=0) * np.linalg.norm(yc) + 1e-12))
        return np.argsort(c)[-10:]

    cols = top10(X, y)
    a, b, c, d = train_test_split(X[:, cols], y, test_size=0.3, random_state=seed, stratify=y)
    leak = accuracy_score(d, LogisticRegression(random_state=seed).fit(a, c).predict(b))
    a, b, c, d = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    cols = top10(a, c)
    clean = accuracy_score(d, LogisticRegression(random_state=seed).fit(a[:, cols], c).predict(b[:, cols]))
    return float(leak), float(clean)


@figure(G)
def prep_leak_fig() -> None:
    """Test accuracy on pure noise over 200 seeds: columns chosen before the split against after it."""
    d = _ml02()
    res = d["res"]
    one = _noise_selection_run(42)
    assert (round(one[0], 4), round(one[1], 4)) == (res["acc_noise_leaky"], res["acc_noise_clean"])
    runs = np.array([_noise_selection_run(s) for s in range(200)])
    fig, ax = new(3.8, 2.9)
    bins = (np.arange(8, 34) - 0.5) / 36
    ax.hist(runs[:, 1], bins=bins, color=BLUE, alpha=0.85, label="chọn cột sau khi chia (đúng)")
    ax.hist(runs[:, 0], bins=bins, color=ORANGE, alpha=0.75, label="chọn cột trước khi chia (rò rỉ)")
    ax.axvline(0.5, color=INK, lw=1, ls="--")
    ax.text(0.505, ax.get_ylim()[1] * 0.92, "đoán bừa", fontsize=10, color=INK)
    ax.set_xlabel("accuracy trên 36 mẫu kiểm tra", fontsize=11)
    ax.set_ylabel("số lần chạy (trên 200)", fontsize=11)
    ax.tick_params(labelsize=10.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), fontsize=10.5, frameon=False, ncol=1)
    save(fig, G, "prep-leak", runs=200, seeds="0..199", test_size=36,
         leaky={"mean": round(float(runs[:, 0].mean()), 3), "min": round(float(runs[:, 0].min()), 3), "max": round(float(runs[:, 0].max()), 3),
                "share_above_0_6": round(float((runs[:, 0] > 0.6).mean()), 3)},
         clean={"mean": round(float(runs[:, 1].mean()), 3), "min": round(float(runs[:, 1].min()), 3), "max": round(float(runs[:, 1].max()), 3),
                "share_above_0_6": round(float((runs[:, 1] > 0.6).mean()), 3)},
         seed42={"leaky": res["acc_noise_leaky"], "clean": res["acc_noise_clean"]}, review_duplicates=_ml02_duplicates())


@figure(G)
def prep_scale_fig() -> None:
    """Share of the squared KNN distance taken by each numeric column, before and after StandardScaler (train split)."""
    from sklearn.model_selection import train_test_split
    d = _ml02()
    house = d["house"]
    X = house.drop(columns=["price_billion"])
    X_tr, _, _, _ = train_test_split(X, house["price_billion"], test_size=0.20, random_state=42)
    num = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    names = ["diện tích", "phòng ngủ", "phòng tắm", "khoảng cách", "tuổi nhà", "tầng"]
    A = X_tr[num].fillna(X_tr[num].median()).to_numpy(float)
    mu, sd = A.mean(axis=0), A.std(axis=0)
    i, j = np.triu_indices(len(A), k=1)
    raw = ((A[i] - A[j]) ** 2).mean(axis=0)
    Z = (A - mu) / sd
    sc = ((Z[i] - Z[j]) ** 2).mean(axis=0)
    raw, sc = raw / raw.sum(), sc / sc.sum()
    fig, ax = new(3.6, 3.6)
    y = np.arange(len(num))[::-1]
    ax.barh(y + 0.2, raw, height=0.38, color=ORANGE, label="chưa chuẩn hóa")
    ax.barh(y - 0.2, sc, height=0.38, color=BLUE, label="sau StandardScaler")
    for yi, v in zip(y, raw):
        ax.text(v + 0.01, yi + 0.2, f"{v * 100:.0f}%" if v >= 0.005 else "<1%", va="center", fontsize=11.5)
    ax.set_yticks(y, names, fontsize=12.5)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("phần của bình phương khoảng cách", fontsize=12)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="x", labelsize=11.5)
    ax.legend(loc="lower right", fontsize=12, frameon=False)
    save(fig, G, "prep-scale", train_rows=int(len(A)), pairs=int(len(i)),
         share_raw={n: round(float(v), 4) for n, v in zip(num, raw)}, share_scaled={n: round(float(v), 4) for n, v in zip(num, sc)},
         train_mean={n: round(float(v), 2) for n, v in zip(num, mu)}, train_std={n: round(float(v), 2) for n, v in zip(num, sd)})


# ---------------------------------------------------------------- ml-21 feature engineering and selection

_ML21: dict = {}


def _ml21() -> dict:
    if _ML21:
        return _ML21
    ns = example("data-science", "ml-21")
    out = recorded_stdout("data-science", "ml-21")
    house = ns["load_csv"](ns["HOUSING_PATH"], ns["HOUSING_URL"])
    retail = ns["load_csv"](ns["RETAIL_PATH"], ns["RETAIL_URL"])
    rt = ns["evaluate_retail_time_features"](retail)
    assert f"{rt['retail_rmse_raw']} -> (thêm is_weekend + sin/cos ngày trong tuần): {rt['retail_rmse_time_fe']}" in out
    te = ns["compare_target_encoding_leakage"](house)
    assert f"Naive In-Fold TE | Train RMSE = {te['train_rmse_naive']} | Test RMSE = {te['test_rmse_naive']}" in out
    sel = ns["run_feature_selection_permutation"](house)
    assert sel["importance_table"].to_string(index=False) in out
    _ML21.update(ns=ns, out=out, house=house, retail=retail, rt=rt, te=te, sel=sel)
    return _ML21


def _retail_dow_ablation(retail) -> dict:
    """Same time split and Ridge as the example, with each way of writing the day of week."""
    import pandas as pd
    from sklearn.linear_model import Ridge
    from sklearn.metrics import root_mean_squared_error
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    r = retail.copy()
    dow = pd.to_datetime(r["date"]).dt.dayofweek
    r["dow"] = dow
    r["is_weekend"] = (dow >= 5).astype(int)
    r["sin_dow"] = np.sin(2.0 * np.pi * dow / 7.0)
    r["cos_dow"] = np.cos(2.0 * np.pi * dow / 7.0)
    for k in range(1, 7):
        r[f"d{k}"] = (dow == k).astype(int)
    y = r["sales"]
    cut = int(len(r) * 0.80)
    base = ["promo", "is_holiday", "temperature_c"]
    sets = {"base": base, "weekend": base + ["is_weekend"], "sincos": base + ["sin_dow", "cos_dow"],
            "weekend+sincos": base + ["is_weekend", "sin_dow", "cos_dow"], "dow_number": base + ["dow"],
            "onehot": base + [f"d{k}" for k in range(1, 7)]}
    out = {}
    for name, cols in sets.items():
        p = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=1.0))]).fit(r.iloc[:cut][cols], y.iloc[:cut])
        out[name] = round(float(root_mean_squared_error(y.iloc[cut:], p.predict(r.iloc[cut:][cols]))), 4)
    out["train_mean_by_dow"] = [round(float(v), 1) for v in y.iloc[:cut].groupby(dow.iloc[:cut]).mean()]
    out["test_days"] = int(len(r) - cut)
    return out


@figure(G)
def fe_cycle_fig() -> None:
    """Day of week as a number against as a point on a circle: Sunday sits next to Monday only on the circle."""
    import matplotlib.pyplot as plt
    d = _ml21()
    days = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]
    k = np.arange(7)
    s, c = np.sin(2 * np.pi * k / 7), np.cos(2 * np.pi * k / 7)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.8, 2.2), gridspec_kw={"width_ratios": [1.25, 1]})
    a1.scatter(k, np.zeros(7), color=[BLUE] * 5 + [ORANGE] * 2, s=40, zorder=3)
    for i in k:
        a1.text(i, 0.12, days[i], ha="center", fontsize=10)
        a1.text(i, -0.22, str(i), ha="center", fontsize=9.5, color=MUTED)
    a1.annotate("", xy=(6, -0.45), xytext=(0, -0.45), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.9})
    a1.text(3, -0.62, "CN cách T2 tới 6", ha="center", fontsize=10)
    a1.set_xlim(-0.6, 6.6)
    a1.set_ylim(-0.8, 0.4)
    a1.axis("off")
    a1.set_title("số thứ tự", fontsize=11)
    t = np.linspace(0, 2 * np.pi, 200)
    a2.plot(np.cos(t), np.sin(t), color=GRID, lw=1)
    a2.scatter(c, s, color=[BLUE] * 5 + [ORANGE] * 2, s=40, zorder=3)
    for i in k:
        a2.text(c[i] * 1.32, s[i] * 1.32, days[i], ha="center", va="center", fontsize=10)
    a2.set_aspect("equal")
    a2.set_xlim(-1.55, 1.55)
    a2.set_ylim(-1.55, 1.55)
    a2.axis("off")
    a2.set_title("(cos, sin)", fontsize=11)
    gap = float(np.hypot(c[6] - c[0], s[6] - s[0]))
    abl = _retail_dow_ablation(d["retail"])
    assert abl["base"] == d["rt"]["retail_rmse_raw"] and abl["weekend+sincos"] == d["rt"]["retail_rmse_time_fe"]
    save(fig, G, "fe-cycle", retail_ablation=abl, sin=[round(float(v), 3) for v in s], cos=[round(float(v), 3) for v in c],
         sun_mon_distance=round(gap, 3), adjacent_distance=round(float(np.hypot(c[1] - c[0], s[1] - s[0])), 3),
         retail_rmse=d["rt"])


@figure(G)
def fe_te_fig() -> None:
    """Encoded value of a random 120-level tag against price on the training rows: in-fold mean against out-of-fold."""
    import matplotlib.pyplot as plt
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import TargetEncoder
    d = _ml21()
    house = d["house"]
    rng = np.random.default_rng(42)
    w = house.copy()
    w["listing_tag"] = [f"TAG_{k:03d}" for k in rng.integers(0, 120, size=len(w))]
    X, y = w.drop(columns=["price_billion"]), w["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    means = y_tr.groupby(X_tr["listing_tag"]).mean()
    naive_tr = X_tr["listing_tag"].map(means).to_numpy()
    naive_te = X_te["listing_tag"].map(means).fillna(float(y_tr.mean())).to_numpy()
    cat = ["district", "condition", "listing_tag"]
    imp = SimpleImputer(strategy="most_frequent").fit(X_tr[cat])
    enc = TargetEncoder(cv=5, smooth="auto", target_type="continuous", random_state=42)
    oof_tr = enc.fit_transform(imp.transform(X_tr[cat]), y_tr)[:, 2]
    oof_te = enc.transform(imp.transform(X_te[cat]))[:, 2]
    fig, axes = plt.subplots(1, 2, figsize=(3.8, 2.5), sharey=True)
    for ax, xv, title in ((axes[0], naive_tr, "mã hóa thẳng"), (axes[1], oof_tr, "mã hóa ngoài fold")):
        r = float(np.corrcoef(xv, y_tr)[0, 1])
        ax.scatter(xv, y_tr, s=7, color=ORANGE if ax is axes[0] else BLUE, alpha=0.5, lw=0)
        ax.set_title(f"{title}\nr = {vn(round(r, 2))}", fontsize=10.5)
        ax.set_xlabel("giá trị mã hóa", fontsize=10.5)
        ax.tick_params(labelsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("giá (tỷ)", fontsize=10.5)
    fig.tight_layout()
    from sklearn.ensemble import RandomForestRegressor
    num = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    Xn = X_tr.copy()
    for col in cat:
        mm = y_tr.groupby(X_tr[col].fillna("MISSING")).mean()
        Xn[col] = X_tr[col].fillna("MISSING").map(mm)
    rf_n = RandomForestRegressor(n_estimators=80, max_depth=8, random_state=42).fit(
        SimpleImputer(strategy="median").fit_transform(Xn[num + cat]), y_tr)
    assert round(float(np.sqrt(np.mean((rf_n.predict(SimpleImputer(strategy="median").fit(Xn[num + cat]).transform(Xn[num + cat])) - y_tr) ** 2))), 4) == d["te"]["train_rmse_naive"]
    Xo = np.c_[SimpleImputer(strategy="median").fit_transform(X_tr[num]),
               TargetEncoder(cv=5, smooth="auto", target_type="continuous", random_state=42).fit_transform(imp.transform(X_tr[cat]), y_tr)]
    rf_o = RandomForestRegressor(n_estimators=80, max_depth=8, random_state=42).fit(Xo, y_tr)
    save(fig, G, "fe-te", rf_importance_listing_tag={"naive": round(float(rf_n.feature_importances_[-1]), 4), "oof": round(float(rf_o.feature_importances_[-1]), 4)},
         rf_importance_area={"naive": round(float(rf_n.feature_importances_[0]), 4), "oof": round(float(rf_o.feature_importances_[0]), 4)},
         y_mean_train=round(float(y_tr.mean()), 3), tags_in_train=int(X_tr["listing_tag"].nunique()),
         train_rows=int(len(X_tr)), tags_by_row_count={str(k): int(v) for k, v in X_tr["listing_tag"].value_counts().value_counts().sort_index().items()}, rows_per_tag=round(len(X_tr) / X_tr["listing_tag"].nunique(), 2),
         corr_train={"naive": round(float(np.corrcoef(naive_tr, y_tr)[0, 1]), 3), "oof": round(float(np.corrcoef(oof_tr, y_tr)[0, 1]), 3)},
         corr_test={"naive": round(float(np.corrcoef(naive_te, y_te)[0, 1]), 3), "oof": round(float(np.corrcoef(oof_te, y_te)[0, 1]), 3)},
         rmse=d["te"], y_var_train=round(float(np.var(y_tr)), 3))


@figure(G)
def fe_perm_fig() -> None:
    """Permutation importance on the validation split, with the injected noise column in orange."""
    d = _ml21()
    tbl = d["sel"]["importance_table"].iloc[::-1]
    fig, ax = new(3.6, 4.0)
    y = np.arange(len(tbl))
    colors = [ORANGE if f == "noise_feature" else BLUE for f in tbl["feature"]]
    ax.barh(y, tbl["pi_mean"], xerr=tbl["pi_std"], color=colors, height=0.6, error_kw={"lw": 0.8, "capsize": 2, "ecolor": INK})
    ax.set_yticks(y, tbl["feature"], fontsize=11.5)
    for lab in ax.get_yticklabels():
        if lab.get_text() == "noise_feature":
            lab.set_color(ORANGE)
    for yi, m in zip(y, tbl["pi_mean"]):
        if m < 0.05:
            ax.text(max(m, 0.0) + 0.05, yi, f"{m:.3f}".replace(".", ",").replace("-", "−"), va="center", fontsize=11)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_xlabel("RMSE tăng khi xáo cột (tỷ)", fontsize=11.5)
    ax.set_xticks([0, 0.5, 1.0], ["0", "0,5", "1"])
    ax.tick_params(axis="x", labelsize=11)
    save(fig, G, "fe-perm", table={f: [float(m), float(s)] for f, m, s in zip(tbl["feature"], tbl["pi_mean"], tbl["pi_std"])},
         val_rmse=d["sel"]["val_rmse_rf_all"], ridge_cv={"base": d["sel"]["ridge_cv_rmse_base"], "fe": d["sel"]["ridge_cv_rmse_fe"]})


# ---------------------------------------------------------------- ds-04 reading a test

_DS04: dict = {}
_DISTRICT_VN = {"Quan 1": "Quận 1", "Quan 3": "Quận 3", "Quan 7": "Quận 7", "Binh Thanh": "Bình Thạnh",
                "Thu Duc": "Thủ Đức", "Go Vap": "Gò Vấp"}


def _ds04() -> dict:
    if _DS04:
        return _DS04
    ns = example("data-science", "ds-04")
    out = recorded_stdout("data-science", "ds-04")
    house = ns["load_csv"](ns["HOUSING_PATH"], ns["HOUSING_URL"])
    churn = ns["load_csv"](ns["CHURN_PATH"], ns["CHURN_URL"])
    hyp = ns["run_group_hypothesis_tests"](house, churn)
    assert (f"Giá nhà Quan 1 ({hyp['q1_mean']} tỷ) vs Thu Duc ({hyp['td_mean']} tỷ): "
            f"t = {hyp['t_stat']}, p-value = {hyp['t_pvalue']:.2e}") in out
    assert f"Chi-square = {hyp['chi2_stat']} (dof={hyp['chi2_dof']}), p-value = {hyp['chi2_pvalue']:.2e}, Cramer's V = {hyp['cramers_v']}" in out
    audit = ns["audit_dataframe_quality"](house, target_col="price_billion", positive_cols=["area_m2", "price_billion"])
    assert f"KS test phân phối area_m2: Split sạch p = {audit['ks_clean_p']} vs Dữ liệu trượt +25% p = {audit['ks_shifted_p']:.2e}" in out
    _DS04.update(ns=ns, out=out, house=house, churn=churn, hyp=hyp, audit=audit)
    return _DS04


def _prices(house, district: str) -> np.ndarray:
    return house.loc[house["district"] == district, "price_billion"].to_numpy()


def _welch_p_draws(a: np.ndarray, b: np.ndarray, n: int, draws: int, rng) -> np.ndarray:
    """Welch t-test p-values for `draws` random subsets of n rows from each group, without replacement."""
    from scipy import stats
    ia = rng.random((draws, len(a))).argsort(axis=1)[:, :n]
    ib = rng.random((draws, len(b))).argsort(axis=1)[:, :n]
    xa, xb = a[ia], b[ib]
    va, vb = xa.var(axis=1, ddof=1) / n, xb.var(axis=1, ddof=1) / n
    t = (xa.mean(axis=1) - xb.mean(axis=1)) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (n - 1) + vb ** 2 / (n - 1))
    p = 2.0 * stats.t.sf(np.abs(t), df)
    ref = stats.ttest_ind(xa[0], xb[0], equal_var=False).pvalue
    assert abs(p[0] - ref) < 1e-12
    return p


@figure(G)
def st_power_fig() -> None:
    """Share of random draws whose Welch test gives p < 0.05, by houses per district, for a big and a smaller gap."""
    d = _ds04()
    house = d["house"]
    rng = np.random.default_rng(42)
    ns_ = list(range(3, 21))
    pairs = [("Quan 1", "Thu Duc", BLUE, "o"), ("Binh Thanh", "Quan 7", ORANGE, "s")]
    shares = {}
    fig, ax = new(3.8, 2.9)
    for a, b, col, mk in pairs:
        pa, pb = _prices(house, a), _prices(house, b)
        sh = [float(np.mean(_welch_p_draws(pa, pb, n, 2000, rng) < 0.05)) for n in ns_]
        gap = float(pa.mean() - pb.mean())
        shares[f"{a} - {b}"] = {"gap": round(gap, 3), "share": dict(zip(ns_, [round(s, 3) for s in sh]))}
        ax.plot(ns_, sh, color=col, marker=mk, ms=4, lw=1.4,
                label=f"{_DISTRICT_VN[a]} và {_DISTRICT_VN[b]}, chênh {vn(round(gap, 2))} tỷ")
    ax.axhline(1, color=GRID, lw=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xticks([3, 5, 10, 15, 20])
    ax.set_xlabel("số căn rút mỗi quận", fontsize=11)
    ax.set_ylabel("số lần p < 0,05", fontsize=11)
    ax.tick_params(labelsize=10.5)
    ax.legend(fontsize=9.5, loc="upper center", bbox_to_anchor=(0.45, -0.3), frameon=False, ncol=1)
    save(fig, G, "st-power", draws=2000, seed=42, shares=shares)


@figure(G)
def st_perm_fig() -> None:
    """Differences of mean price after shuffling the district labels of Quận 1 and Thủ Đức 10,000 times."""
    d = _ds04()
    house = d["house"]
    q, t = _prices(house, "Quan 1"), _prices(house, "Thu Duc")
    obs = float(q.mean() - t.mean())
    assert round(float(q.mean()), 3) == d["hyp"]["q1_mean"] and round(float(t.mean()), 3) == d["hyp"]["td_mean"]
    allp = np.r_[q, t]
    rng = np.random.default_rng(42)
    diffs = np.empty(10000)
    for i in range(10000):
        p = rng.permutation(allp)
        diffs[i] = p[: len(q)].mean() - p[len(q):].mean()
    fig, ax = new(3.8, 2.6)
    ax.hist(diffs, bins=40, color=BLUE_TINT, edgecolor=BLUE, lw=0.6)
    ax.axvline(obs, color=ORANGE, lw=2)
    ax.text(obs - 0.12, ax.get_ylim()[1] * 0.9, f"thật: {vn(round(obs, 2))}", ha="right", fontsize=10.5, color=ORANGE)
    ax.set_xlabel("chênh lệch khi xáo nhãn (tỷ)", fontsize=10.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(labelsize=10.5)
    save(fig, G, "st-perm", shuffles=10000, seed=42, observed=round(obs, 3), perm_sd=round(float(diffs.std()), 3),
         max_abs=round(float(np.abs(diffs).max()), 3), at_least_observed=int((np.abs(diffs) >= obs).sum()),
         n=[int(len(q)), int(len(t))], sd=[round(float(q.std(ddof=1)), 3), round(float(t.std(ddof=1)), 3)])


@figure(G)
def st_ci_fig() -> None:
    """Gap in mean price between district pairs with the Welch 95% confidence interval."""
    from scipy import stats
    d = _ds04()
    house = d["house"]
    pairs = [("Quan 1", "Thu Duc"), ("Binh Thanh", "Quan 7"), ("Quan 3", "Binh Thanh"), ("Thu Duc", "Go Vap")]
    rows = []
    for a, b in pairs:
        r = stats.ttest_ind(_prices(house, a), _prices(house, b), equal_var=False)
        ci = r.confidence_interval(0.95)
        gap = float(_prices(house, a).mean() - _prices(house, b).mean())
        rows.append((a, b, gap, float(ci.low), float(ci.high), float(r.pvalue), float(r.statistic)))
    assert round(rows[0][6], 4) == d["hyp"]["t_stat"]
    fig, ax = new(3.6, 3.2)
    y = np.arange(len(rows))[::-1] * 1.0
    for yi, (a, b, g, lo, hi, p, _) in zip(y, rows):
        col = ORANGE if lo <= 0 <= hi else BLUE
        ax.plot([lo, hi], [yi, yi], color=col, lw=2.6, solid_capstyle="butt")
        ax.plot(g, yi, "o" if col == BLUE else "s", color=col, ms=7)
        ax.text(0.12, yi + 0.3, f"{_DISTRICT_VN[a]} − {_DISTRICT_VN[b]}", fontsize=11, va="bottom")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.75, 5.4)
    ax.set_ylim(-0.4, y.max() + 0.8)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xlabel("chênh giá trung bình (tỷ)", fontsize=11)
    ax.tick_params(axis="x", labelsize=11)
    save(fig, G, "st-ci", pairs={f"{a} - {b}": {"gap": round(g, 3), "ci95": [round(lo, 3), round(hi, 3)],
                                                "p": float(f"{p:.3g}"), "t": round(t, 3)} for a, b, g, lo, hi, p, t in rows})


@figure(G)
def st_ks_fig() -> None:
    """Empirical CDFs of floor area: training split against the test split, and against the test split scaled by 1.25."""
    from scipy import stats
    from sklearn.model_selection import train_test_split
    d = _ds04()
    a = d["house"]["area_m2"].dropna().to_numpy()
    tr, te = train_test_split(a, test_size=0.20, random_state=42)
    k1, k2 = stats.ks_2samp(tr, te), stats.ks_2samp(tr, te * 1.25)
    assert round(float(k1.pvalue), 4) == d["audit"]["ks_clean_p"] and f"{k2.pvalue:.2e}" == f"{d['audit']['ks_shifted_p']:.2e}"
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(3.8, 3.0), sharey=True)
    grid = np.linspace(0, 280, 1200)
    ecdf = lambda v: np.searchsorted(np.sort(v), grid, side="right") / len(v)  # noqa: E731
    for ax, other, k, title in ((axes[0], te, k1, "chia ngẫu nhiên"), (axes[1], te * 1.25, k2, "tập kiểm tra × 1,25")):
        f1, f2 = ecdf(tr), ecdf(other)
        i = int(np.argmax(np.abs(f1 - f2)))
        ax.plot(grid, f1, color=BLUE, lw=1.5, label="tập học")
        ax.plot(grid, f2, color=ORANGE, lw=1.5, ls="--", label="tập kiểm tra")
        ax.plot([grid[i], grid[i]], [f1[i], f2[i]], color=INK, lw=1.6)
        ax.set_title(f"{title}\nD = {vn(round(float(k.statistic), 2))}", fontsize=10.5)
        ax.set_xlabel("diện tích (m²)", fontsize=10.5)
        ax.set_xlim(0, 200)
        ax.set_xticks([0, 100, 200])
        ax.tick_params(labelsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=10, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, G, "st-ks", n=[int(len(tr)), int(len(te))], D={"clean": round(float(k1.statistic), 4), "shifted": round(float(k2.statistic), 4)},
         p={"clean": round(float(k1.pvalue), 4), "shifted": float(f"{k2.pvalue:.3g}")})



# ---------------------------------------------------------------- fnd-04 linear algebra

def _fnd04() -> dict:
    ns = example("data-science", "fnd-04")
    out = recorded_stdout("data-science", "fnd-04")
    u, v, q = np.array([3.0, 4.0]), np.array([4.0, 3.0]), np.array([-4.0, 3.0])
    assert f"Tích vô hướng u . v = {float(np.dot(u, v)):.1f}, cosine(u, v) = {ns['cosine_similarity'](u, v):.4f}" in out
    assert f"Tích vô hướng u . q = {float(np.dot(u, q)):.1f}, cosine(u, q) = {ns['cosine_similarity'](u, q):.4f}" in out
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    rep = ns["analyze_square_matrix"](A, A @ np.array([2.0, 1.0]))
    assert f"Trị riêng của A: {np.round(rep['eigvals'], 4).tolist()}" in out
    return {"ns": ns, "u": u, "v": v, "q": q, "A": A, "rep": rep}


@figure(G)
def la_dot_fig() -> None:
    """u, v and q as arrows: v almost along u (cosine 0.96), q at a right angle (dot product 0)."""
    import matplotlib.pyplot as plt
    d = _fnd04()
    u, v, q = d["u"], d["v"], d["q"]
    cos_uv = d["ns"]["cosine_similarity"](u, v)
    ang = float(np.degrees(np.arccos(cos_uv)))
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    for vec, col, name, dx, dy in ((u, BLUE, "u = (3; 4)", 0.15, 0.25), (v, BLUE, "v = (4; 3)", 0.2, -0.35),
                                   (q, ORANGE, "q = (−4; 3)", -0.2, 0.25)):
        ax.annotate("", xy=vec, xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "color": col, "lw": 2, "mutation_scale": 14})
        ax.text(vec[0] + dx, vec[1] + dy, name, fontsize=11, color=col, ha="left" if vec[0] > 0 else "right")
    a_u, a_v, a_q = (float(np.degrees(np.arctan2(w[1], w[0]))) for w in (u, v, q))
    from matplotlib.patches import Arc
    ax.add_patch(Arc((0, 0), 2.6, 2.6, theta1=a_v, theta2=a_u, color=INK, lw=1))
    ax.text(1.75, 1.15, f"{vn(round(ang, 1))}°", fontsize=10.5)
    s = 0.45
    uu, qq = u / np.linalg.norm(u) * s, q / np.linalg.norm(q) * s
    ax.plot([uu[0], uu[0] + qq[0], qq[0]], [uu[1], uu[1] + qq[1], qq[1]], color=INK, lw=1)
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    ax.set_xlim(-5.6, 5.6)
    ax.set_ylim(-0.6, 5.0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    save(fig, G, "la-dot", cos_uv=round(cos_uv, 4), angle_uv=round(ang, 2), dot_uq=float(np.dot(u, q)))


@figure(G)
def la_map_fig() -> None:
    """The unit circle under A = [[2,1],[1,2]] (an ellipse stretched 3 times along (1,1)) and under the singular B."""
    import matplotlib.pyplot as plt
    d = _fnd04()
    A = d["A"]
    B = np.array([[1.0, 2.0], [2.0, 4.0]])
    vals, vecs = d["rep"]["eigvals"], d["rep"]["eigvecs"]
    t = np.linspace(0, 2 * np.pi, 400)
    circ = np.vstack([np.cos(t), np.sin(t)])
    fig, axes = plt.subplots(1, 2, figsize=(3.8, 2.4))
    for ax, M, title in ((axes[0], A, "A, det = 3"), (axes[1], B, "B, det = 0")):
        img = M @ circ
        ax.plot(circ[0], circ[1], color=MUTED, lw=1, ls="--")
        ax.plot(img[0], img[1], color=BLUE, lw=1.8)
        ax.set_title(title, fontsize=10.5)
        ax.set_aspect("equal")
        ax.set_xlim(-4.6, 4.6)
        ax.set_ylim(-4.6, 4.6)
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.axvline(0, color=GRID, lw=0.8, zorder=0)
        ax.axis("off")
    for lam, w in zip(vals, vecs.T):
        w = w if w[0] > 0 else -w
        ax0 = axes[0]
        ax0.annotate("", xy=lam * w, xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 1.6, "mutation_scale": 11})
        ax0.text(lam * w[0] + 0.2, lam * w[1] + (0.1 if w[1] > 0 else -0.7), f"× {vn(round(float(lam), 2))}", fontsize=10.5, color=ORANGE)
    area_ratio = abs(float(np.linalg.det(A)))
    fig.tight_layout()
    save(fig, G, "la-map", eigvals=[round(float(x), 4) for x in vals],
         eigvecs=[[round(float(x), 4) for x in col] for col in vecs.T], det_A=round(float(np.linalg.det(A)), 6),
         area_ratio=round(area_ratio, 6), rank_B=int(np.linalg.matrix_rank(B)))


# ---------------------------------------------------------------- fnd-05 derivative, chain rule, gradient

def _fnd05() -> dict:
    ns = example("data-science", "fnd-05")
    out = recorded_stdout("data-science", "fnd-05")
    r = ns["single_sample_backward"](x=2.0, y=5.0, w=1.5, b=1.0)
    assert f"grad_w = {r['grad_w']:.2f}, grad_b = {r['grad_b']:.2f}" in out
    X, y, w = np.array([[1.0, 2.0], [2.0, 0.0]]), np.array([5.0, 3.0]), np.array([1.0, 1.0])
    loss, gw, gb = ns["mse_loss_and_grad"](X, y, w, 0.0)
    assert f"Loss = {loss:.4f}" in out and f"grad_w giải tích: {np.round(gw, 6).tolist()}" in out
    return {"ns": ns, "X": X, "y": y, "w": w, "loss": loss, "gw": gw}


@figure(G)
def cal_slope_fig() -> None:
    """Loss of one sample as a function of w (b fixed at 1): tangent at w = 1.5 and the step to w = 1.7."""
    d = _fnd05()
    f = d["ns"]["single_sample_backward"]
    ws = np.linspace(0.6, 2.9, 300)
    L = np.array([f(x=2.0, y=5.0, w=float(w), b=1.0)["loss"] for w in ws])
    r0 = f(x=2.0, y=5.0, w=1.5, b=1.0)
    w1 = 1.5 - 0.1 * r0["grad_w"]
    r1 = f(x=2.0, y=5.0, w=w1, b=1.0)
    fig, ax = new(3.8, 2.8)
    ax.plot(ws, L, color=BLUE, lw=1.8)
    tw = np.linspace(1.05, 1.95, 2)
    ax.plot(tw, r0["loss"] + r0["grad_w"] * (tw - 1.5), color=ORANGE, lw=1.4, ls="--")
    ax.plot([1.5], [r0["loss"]], "o", color=ORANGE, ms=6, zorder=3)
    ax.plot([w1], [r1["loss"]], "s", color=ORANGE, ms=6, zorder=3)
    ax.annotate("", xy=(w1, r1["loss"] + 0.12), xytext=(1.5, r0["loss"] + 0.12),
                arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1})
    ax.text(1.53, r0["loss"] + 0.2, "bước 0,1 × 2", fontsize=10)
    ax.text(0.95, 1.35, "độ dốc −2", fontsize=10.5, color=ORANGE)
    ax.plot([2.0], [0.0], "o", color=BLUE, ms=5)
    ax.text(2.06, 0.08, "độ dốc 0", fontsize=10.5, color=BLUE)
    ax.set_xlabel("w", fontsize=11)
    ax.set_ylabel("mất mát L", fontsize=11)
    ax.set_ylim(-0.1, 2.6)
    ax.tick_params(labelsize=10.5)
    save(fig, G, "cal-slope", loss_at_15=r0["loss"], grad_w=r0["grad_w"], w_after=round(w1, 4), loss_after=round(r1["loss"], 4),
         minimum_w=2.0)


@figure(G)
def cal_grad_fig() -> None:
    """Contours of the two-sample batch loss over (w1, w2) with the gradient step at (1, 1)."""
    d = _fnd05()
    f, X, y = d["ns"]["mse_loss_and_grad"], d["X"], d["y"]
    g1, g2 = np.meshgrid(np.linspace(0.2, 2.4, 241), np.linspace(0.2, 2.4, 241))
    Z = np.array([[f(X, y, np.array([a, b]), 0.0)[0] for a, b in zip(ra, rb)] for ra, rb in zip(g1, g2)])
    w_min = np.linalg.solve(X, y)
    assert abs(f(X, y, w_min, 0.0)[0]) < 1e-20
    fig, ax = new(3.4, 3.4)
    ax.contour(g1, g2, Z, levels=[0.1, 0.4, 0.8, 1.25, 2, 3, 4.5], colors=[MUTED], linewidths=0.8)
    w, gw = d["w"], d["gw"]
    step = -0.25 * gw
    ax.annotate("", xy=w + step, xytext=w, arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 2, "mutation_scale": 14})
    ax.plot(*w, "s", color=ORANGE, ms=6)
    ax.plot(*w_min, "o", color=BLUE, ms=7)
    ax.text(w[0] + 0.05, w[1] - 0.17, "(1; 1)", fontsize=10.5, color=ORANGE)
    ax.text(w_min[0] + 0.06, w_min[1] + 0.06, "cực tiểu", fontsize=10.5, color=BLUE)
    ax.set_xlabel("$w_1$", fontsize=11)
    ax.set_ylabel("$w_2$", fontsize=11)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=10.5)
    save(fig, G, "cal-grad", loss=d["loss"], grad=[float(v) for v in gw], minimum=[round(float(v), 4) for v in w_min],
         arrow=[float(v) for v in step])


# ---------------------------------------------------------------- fnd-06 Bayes and base rates

@figure(G)
def prob_bayes_fig() -> None:
    """Of 1,000 mails, those that contain the word, split into spam and normal, at base rates 20% and 2%."""
    ns = example("data-science", "fnd-06")
    out = recorded_stdout("data-science", "fnd-06")
    rows = []
    for prior in (0.20, 0.02):
        post, _, ev = ns["bayes_posterior"](prior=prior, likelihood_pos=0.75, likelihood_neg=0.10)
        spam, normal = 1000 * prior * 0.75, 1000 * (1 - prior) * 0.10
        assert abs(spam / (spam + normal) - post) < 1e-12 and abs((spam + normal) / 1000 - ev) < 1e-12
        rows.append((prior, spam, normal, post))
    assert f"P(Spam | X=1) = {rows[0][3]:.6f}" in out and f"P(Spam | X=1)={rows[1][3]:.6f}" in out
    fig, ax = new(3.8, 2.2)
    for i, (prior, spam, normal, post) in enumerate(rows):
        y = 1 - i
        ax.barh(y, spam, color=BLUE, height=0.5)
        ax.barh(y, normal, left=spam, color=ORANGE, height=0.5, hatch="//", edgecolor="white", lw=0)
        ax.text(-4, y, f"nền {vn(prior * 100, 0)}%", ha="right", va="center", fontsize=11)
        ax.text(spam + normal + 4, y, f"{vn(post * 100, 1)}% spam", va="center", fontsize=11)
        ax.text(spam / 2, y - 0.42, vn(spam, 0), ha="center", fontsize=10.5, color=BLUE)
        ax.text(spam + normal / 2, y - 0.42, vn(normal, 0), ha="center", fontsize=10.5, color=ORANGE)
    ax.set_xlim(0, 330)
    ax.set_ylim(-0.75, 1.45)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("số thư có từ X, trong 1.000 thư", fontsize=10.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="spam"), Patch(facecolor=ORANGE, hatch="//", edgecolor="white", label="thư thường")],
              fontsize=10, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(1.0, 1.12))
    save(fig, G, "prob-bayes", rows=[{"prior": p, "spam_with_word": s, "normal_with_word": n, "posterior": round(q, 6)}
                                     for p, s, n, q in rows], likelihood={"spam": 0.75, "normal": 0.10})


# ---------------------------------------------------------------- fnd-07 gradient descent and learning rate

def _fnd07() -> dict:
    ns = example("data-science", "fnd-07")
    out = recorded_stdout("data-science", "fnd-07")
    loss = lambda w: (w - 3.0) ** 2 + 1.0  # noqa: E731
    grad = lambda w: 2.0 * (w - 3.0)  # noqa: E731
    runs = {}
    for lr in (0.02, 0.2, 0.5, 1.1):
        r = ns["gradient_descent_1d"](loss, grad, w0=8.0, lr=lr, n_steps=5)
        runs[lr] = [h["w"] for h in r["history"]]
        if lr != 0.2:
            assert f"lr = {lr:<4}: w_1 = {runs[lr][1]:.4f}" in out
    assert "Bước 1: w = 6.0000" in out
    return {"ns": ns, "out": out, "runs": runs}


@figure(G)
def opt_lr_fig() -> None:
    """w over five gradient descent steps on (w - 3)^2 + 1 from w = 8, for four learning rates."""
    d = _fnd07()
    runs = d["runs"]
    fig, ax = new(3.8, 3.0)
    styles = {0.02: (MUTED, "o", "-", "η = 0,02"), 0.2: (BLUE, "o", "-", "η = 0,2"),
              0.5: (GREEN, "^", "-", "η = 0,5"), 1.1: (ORANGE, "s", "--", "η = 1,1")}
    for lr, ws in runs.items():
        col, mk, ls, lab = styles[lr]
        ax.plot(range(len(ws)), ws, color=col, marker=mk, ls=ls, ms=4.5, lw=1.5, label=lab)
    ax.axhline(3, color=INK, lw=0.8, label="đáy w = 3")
    ax.set_xlabel("bước", fontsize=11)
    ax.set_ylabel("w", fontsize=11)
    ax.set_xlim(-0.2, 5.3)
    ax.set_xticks(range(6))
    ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, frameon=False)
    save(fig, G, "opt-lr", w_by_step={str(lr): [round(w, 4) for w in ws] for lr, ws in runs.items()},
         factor={str(lr): round(1 - 2 * lr, 2) for lr in runs})


@figure(G)
def opt_zigzag_fig() -> None:
    """Gradient descent on 0.5 (w1^2 + 9 w2^2) from (4, 2): learning rate 0.1 against 0.2."""
    d = _fnd07()
    ns = d["ns"]
    loss = lambda w: float(0.5 * (w[0] ** 2 + 9.0 * w[1] ** 2))  # noqa: E731
    grad = lambda w: np.array([w[0], 9.0 * w[1]])  # noqa: E731
    r1 = ns["gradient_descent_nd"](loss, grad, w0=np.array([4.0, 2.0]), lr=0.1, n_steps=15)
    r2 = ns["gradient_descent_nd"](loss, grad, w0=np.array([4.0, 2.0]), lr=0.2, n_steps=15)
    assert f"Sau 15 bước (lr=0.1): w = {np.round(r1['w_final'], 6).tolist()}" in d["out"]
    assert str(np.round(r2["trajectory"][:5], 4).tolist()) in d["out"]
    g1, g2 = np.meshgrid(np.linspace(-0.6, 4.6, 300), np.linspace(-2.3, 2.3, 300))
    Z = 0.5 * (g1 ** 2 + 9 * g2 ** 2)
    fig, ax = new(3.8, 2.6)
    ax.contour(g1, g2, Z, levels=[0.5, 2, 5, 10, 18, 26], colors=["#d3cec4"], linewidths=0.9)
    t1, t2 = r1["trajectory"], r2["trajectory"]
    ax.plot(t1[:, 0], t1[:, 1], color=BLUE, marker="o", ms=3.5, lw=1.4, label="η = 0,1")
    ax.plot(t2[:, 0], t2[:, 1], color=ORANGE, marker="s", ms=3.5, lw=1.2, ls="--", label="η = 0,2")
    ax.plot([0], [0], "*", color=INK, ms=9)
    ax.set_xlabel("$w_1$ (hướng thoải)", fontsize=10.5)
    ax.set_ylabel("$w_2$ (dốc)", fontsize=10.5)
    ax.set_aspect("equal")
    ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=False)
    save(fig, G, "opt-zigzag", final={"0.1": [round(float(v), 4) for v in r1["w_final"]], "0.2": [round(float(v), 4) for v in r2["w_final"]]},
         loss_final={"0.1": round(float(r1["loss_final"]), 4), "0.2": round(float(r2["loss_final"]), 4)},
         steps=15, max_stable_lr=round(2 / 9, 4))
