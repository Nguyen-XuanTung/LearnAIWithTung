"""Figures for Machine Learning lessons (ml-fundamentals, model-evaluation, ml-advanced, unsupervised)."""

from __future__ import annotations

import math

import numpy as np

from . import BLUE, BLUE_TINT, GREEN, GRID, INK, MUTED, ORANGE, ORANGE_TINT, ROOT, example, figure, new, pct, save, vn

G = "ml"


# ---------------------------------------------------------------- shared data

def curved_dataset(n: int = 60, seed: int = 3) -> list[tuple[float, float, str]]:
    """Exact port of curvedDataset in src/sims/math/knn.ts: the KNN sims and these figures share data."""
    s = seed & 0xFFFFFFFF

    def rnd() -> float:
        nonlocal s
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        return s / 4294967296

    pts = []
    for _ in range(n):
        x = 0.3 + rnd() * 9.4
        y = 0.3 + rnd() * 9.4
        boundary = 5 + 2.2 * math.sin(x / 1.6)
        label = "A" if y > boundary else "B"
        if rnd() < 0.1:
            label = "B" if label == "A" else "A"
        pts.append((x, y, label))
    return pts


def knn_vote(train: list[tuple[float, float, str]], x: float, y: float, k: int) -> str:
    """Same rule as KnnRegions.tsx: stable sort by squared distance, 'A' wins only with a strict majority."""
    order = sorted(range(len(train)), key=lambda i: ((train[i][0] - x) ** 2 + (train[i][1] - y) ** 2, i))
    a = sum(1 for i in order[:k] if train[i][2] == "A")
    return "A" if a > k - a else "B"


# Six students of the KNN lesson: (name, study hours per week, absences, passed?)
STUDENTS = [("A", 2, 5, False), ("B", 3, 4, False), ("C", 6, 1, True), ("D", 7, 2, True), ("E", 4, 2, True), ("F", 5, 5, False)]
Q = (4, 4)


def scatter_pass_fail(ax, pts, size=70, letters=True):
    for name, x, y, ok in pts:
        ax.scatter([x], [y], s=size, marker="o" if ok else "s", color=BLUE if ok else ORANGE, zorder=3,
                   edgecolor="white", linewidth=1.2)
        if letters:
            ax.annotate(name, (x, y), xytext=(7, 6), textcoords="offset points", fontsize=11, color=INK, weight="bold")


@figure(G)
def knn_vote_fig() -> None:
    fig, ax = new(4.6, 3.6)
    dist = sorted(((math.dist(Q, (x, y)), n, x, y, ok) for n, x, y, ok in STUDENTS))
    near = dist[:3]
    ax.add_patch(__import__("matplotlib.patches", fromlist=["Circle"]).Circle(Q, near[-1][0], fill=True, color=GRID, zorder=0))
    offsets = {"B": (-4, -16), "F": (10, -10), "E": (6, -4)}
    for d, n, x, y, ok in near:
        ax.plot([Q[0], x], [Q[1], y], color=INK, lw=1.4, zorder=2)
        label = f"{d:.2f}".replace(".", ",").rstrip("0").rstrip(",")
        ax.annotate(label, ((Q[0] + x) / 2, (Q[1] + y) / 2), xytext=offsets.get(n, (4, 4)), textcoords="offset points",
                    fontsize=10.5, color=MUTED)
    scatter_pass_fail(ax, STUDENTS)
    ax.scatter([Q[0]], [Q[1]], s=150, marker="*", color=INK, zorder=4)
    ax.annotate("Q", Q, xytext=(9, 2), textcoords="offset points", fontsize=11.5, weight="bold")
    ax.set_xlim(0.5, 8)
    ax.set_ylim(0, 6.3)
    ax.set_aspect("equal")
    ax.set_xlabel("Giờ tự học mỗi tuần")
    ax.set_ylabel("Buổi nghỉ")
    ax.scatter([], [], marker="o", color=BLUE, label="Đỗ")
    ax.scatter([], [], marker="s", color=ORANGE, label="Trượt")
    ax.legend(loc="upper right", ncol=2, handletextpad=0.2, columnspacing=0.8)
    votes = {"Đỗ": sum(1 for *_, ok in near if ok), "Trượt": sum(1 for *_, ok in near if not ok)}
    ax.set_title(f"K = 3: Trượt {votes['Trượt']} phiếu, Đỗ {votes['Đỗ']} phiếu", loc="left")
    save(fig, G, "knn-vote", neighbours=[n for _, n, *_ in near], distances=[round(d, 3) for d, *_ in near], votes=votes)


@figure(G)
def knn_regions_fig() -> None:
    train = curved_dataset(60, 3)
    test = curved_dataset(200, 99)
    xs = np.linspace(0, 10, 160)
    for k in (1, 15):
        grid = np.array([[1 if knn_vote(train, x, y, k) == "A" else 0 for x in xs] for y in xs])
        acc_train = np.mean([knn_vote(train, x, y, k) == lab for x, y, lab in train])
        acc_test = np.mean([knn_vote(train, x, y, k) == lab for x, y, lab in test])
        fig, ax = new(3.6, 3.6)
        from matplotlib.colors import ListedColormap

        ax.imshow(grid, origin="lower", extent=(0, 10, 0, 10), cmap=ListedColormap([ORANGE_TINT, BLUE_TINT]), interpolation="nearest")
        cx = np.linspace(0, 10, 200)
        ax.plot(cx, 5 + 2.2 * np.sin(cx / 1.6), color=MUTED, lw=1.3, ls="--")
        for x, y, lab in train:
            ax.scatter([x], [y], s=36, marker="o" if lab == "A" else "s", color=BLUE if lab == "A" else ORANGE,
                       edgecolor="white", linewidth=0.8, zorder=3)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"K = {k}", loc="left")
        save(fig, G, f"knn-regions-k{k}", k=k, train_acc=round(float(acc_train), 3), test_acc=round(float(acc_test), 3),
             data="curvedDataset(60, 3) và curvedDataset(200, 99) như mô phỏng knn-regions")


@figure(G)
def knn_scale_fig() -> None:
    """Neighbourhood of Q drawn in the original units (hours, sessions) under two distance measures.

    With absences in minutes (1 session = 90 minutes) the points within the distance of the third
    neighbour form an ellipse 90 times wider than tall: a thin horizontal band. Hours stop mattering.
    """
    from matplotlib.patches import Ellipse

    for unit, scale in (("buổi", 1), ("phút", 90)):
        dist = sorted(((math.hypot(Q[0] - x, (Q[1] - y) * scale), n, x, y, ok) for n, x, y, ok in STUDENTS))
        near = dist[:3]
        r = near[-1][0]
        fig, ax = new(3.6, 3.3)
        ax.add_patch(Ellipse(Q, 2 * r, 2 * r / scale, color=GRID, zorder=0))
        for d, n, x, y, ok in near:
            ax.plot([Q[0], x], [Q[1], y], color=INK, lw=1.4, zorder=2)
        scatter_pass_fail(ax, STUDENTS, size=60)
        ax.scatter([Q[0]], [Q[1]], s=130, marker="*", color=INK, zorder=4)
        ax.set_xlim(0.5, 8)
        ax.set_ylim(0, 6.3)
        ax.set_aspect("equal")
        ax.set_xlabel("Giờ tự học")
        ax.set_ylabel("Buổi nghỉ")
        ax.set_title(f"Nghỉ tính bằng {unit}", loc="left")
        names = ", ".join(sorted(n for _, n, *_ in near))
        save(fig, G, f"knn-scale-{'buoi' if scale == 1 else 'phut'}", unit=unit, neighbours=sorted(n for _, n, *_ in near),
             radius=round(r, 3))


@figure(G)
def knn_wine_fig() -> None:
    """Accuracy of the same KNN (K = 5) on load_wine with and without StandardScaler, from the ml-07 example."""
    res = example("ml-fundamentals", "ml-07")["demonstrate_scaling_on_wine"]()
    fig, ax = new(4.6, 2.3)
    rows = [("Không chuẩn hóa", res["raw_acc"], "#b8b2a7"), ("Có chuẩn hóa", res["scaled_acc"], BLUE)]
    for i, (label, acc, colour) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, acc, height=0.56, color=colour)
        ax.text(acc + 0.015, y, pct(acc), va="center", ha="left", fontsize=13, fontweight="bold", color=INK)
    ax.set_yticks([1, 0], [r[0] for r in rows], fontsize=12)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Đoán đúng trên tập kiểm tra")
    ax.set_title("KNN, K = 5, tập rượu vang", loc="left")
    save(fig, G, "knn-wine", raw_acc=res["raw_acc"], scaled_acc=res["scaled_acc"])


# ---------------------------------------------------------------- ml-03 linear regression

def recorded_stdout(course: str, lesson: str) -> str:
    import json

    return json.loads((ROOT / "src" / "generated" / "examples" / f"{lesson}.json").read_text(encoding="utf-8"))["stdout"]


_HOUSING: dict = {}


def housing() -> dict:
    """The ml-03 split and both fitted pipelines, computed by the example's own functions."""
    if not _HOUSING:
        from sklearn.model_selection import train_test_split

        ns = example("ml-fundamentals", "ml-03")
        df = ns["load_housing_data"]()
        X = df[ns["NUM_COLS"] + ns["CAT_COLS"]]
        y = df["price_billion"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=ns["SEED"])
        res = ns["fit_simple_and_multiple"](X_train, X_test, y_train, y_test)
        reg = res["simple_pipe"].named_steps["reg"]
        out = recorded_stdout("ml-fundamentals", "ml-03")
        line = f"price = {reg.coef_[0]:.4f} * area_m2 + ({reg.intercept_:.4f})"
        assert line in out, line
        for key, label in (("simple_test", "Simple Test  ->"), ("multi_test", "Multi  Test  ->")):
            assert f"{label} MAE={res[key]['mae']:.4f}" in out and f"R2={res[key]['r2']:.4f}" in out, key
        _HOUSING.update(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, res=res,
                        w=float(reg.coef_[0]), b=float(reg.intercept_))
    return _HOUSING


@figure(G)
def linreg_fit_fig() -> None:
    """480 training houses, the one-feature OLS line and one house's residual."""
    h = housing()
    x = h["X_train"]["area_m2"].to_numpy()
    y = h["y_train"].to_numpy()
    w, b = h["w"], h["b"]
    fig, ax = new(4.6, 3.1)
    ax.scatter(x, y, s=14, color=BLUE, alpha=0.45, linewidths=0, label="480 căn đã biết giá")
    xs = np.array([20, 260])
    ax.plot(xs, w * xs + b, color=ORANGE, lw=2.4, label="đường hồi quy")
    # One house close to 100 m2 with a clearly visible residual: the reader can see what e means.
    near = np.where((x > 95) & (x < 105))[0]
    i = int(near[np.argmax(y[near] - (w * x[near] + b))])
    xi, yi = float(x[i]), float(y[i])
    yhat = w * xi + b
    ax.plot([xi, xi], [yhat, yi], color=INK, lw=1.6)
    ax.scatter([xi], [yi], s=46, color=BLUE, edgecolors=INK, linewidths=1.2, zorder=4)
    ax.annotate(f"phần dư của căn này\ne = {vn(yi - yhat, 2)} tỷ", (xi + 1.5, (yi + yhat) / 2), xytext=(150, 3.2),
                fontsize=11, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    ax.set_xlim(20, 260)
    ax.set_ylim(0, 24)
    ax.set_xlabel("Diện tích (m²)")
    ax.set_ylabel("Giá (tỷ đồng)")
    ax.legend(loc="upper left", fontsize=10.5, frameon=False)
    save(fig, G, "linreg-fit", w=round(w, 4), b=round(b, 4), house_area=xi, house_price=yi, house_pred=round(yhat, 3))


HAND_HOUSES = [(50, 5.0), (100, 8.0), (150, 14.0)]


@figure(G)
def linreg_hand_fig() -> None:
    """Three houses and two candidate lines through the origin: the OLS line has the smaller squared error."""
    xs = np.array([p[0] for p in HAND_HOUSES], dtype=float)
    ys = np.array([p[1] for p in HAND_HOUSES])
    w_ols, b_ols = np.polyfit(xs, ys, 1)
    assert abs(w_ols - 0.09) < 1e-12 and abs(b_ols) < 1e-9
    for w in (0.1, 0.09):
        e = ys - w * xs
        sse = float(np.sum(e ** 2))
        fig, ax = new(2.6, 2.6)
        line = np.array([0, 170])
        ax.plot(line, w * line, color=ORANGE, lw=2.2)
        for xi, yi, ei in zip(xs, ys, e):
            if abs(ei) > 1e-9:
                ax.plot([xi, xi], [yi, yi - ei], color=INK, lw=1.5)
            ax.text(xi + 6, yi - ei / 2 - (0.9 if ei == 0 else 0), vn(ei, 2), fontsize=11, va="center", color=INK)
        ax.scatter(xs, ys, s=60, color=BLUE, zorder=4)
        ax.set_xlim(0, 175)
        ax.set_ylim(0, 17)
        ax.set_xticks([0, 50, 100, 150])
        ax.set_yticks([0, 5, 10, 15])
        ax.set_xlabel("Diện tích (m²)")
        ax.set_title(f"ŷ = {vn(w, 2)} · x\ntổng bình phương {vn(sse, 2)}", fontsize=11.5)
        save(fig, G, f"linreg-hand-{vn(w, 2).replace(',', '')}", w=w, residuals=[round(float(v), 3) for v in e], sse=round(sse, 4))


@figure(G)
def linreg_pred_fig() -> None:
    """Predicted against true price on the 120 test houses, one feature against eight."""
    h = housing()
    yt = h["y_test"].to_numpy()
    res = h["res"]
    simple = res["simple_pipe"].predict(h["X_test"][["area_m2"]])
    multi = res["multi_pred_test"]
    for name, pred, key, title in (("simple", simple, "simple_test", "Chỉ diện tích"), ("multi", multi, "multi_test", "Đủ 8 cột")):
        fig, ax = new(2.6, 2.6)
        ax.plot([0, 24], [0, 24], color=MUTED, lw=1.2, ls="--")
        ax.scatter(yt, pred, s=16, color=BLUE, alpha=0.6, linewidths=0)
        ax.set_xlim(0, 24)
        ax.set_ylim(0, 24)
        ax.set_aspect("equal")
        ax.set_xticks([0, 10, 20])
        ax.set_yticks([0, 10, 20])
        ax.set_xlabel("Giá thật")
        ax.set_ylabel("Giá đoán")
        ax.set_title(f"{title}\nR² = {vn(res[key]['r2'], 2)}", fontsize=11.5)
        save(fig, G, f"linreg-pred-{name}", r2=round(res[key]["r2"], 4), mae=round(res[key]["mae"], 4))


@figure(G)
def linreg_resid_fig() -> None:
    """Residuals of the eight-column model on the test houses, with the largest test house marked."""
    h = housing()
    pred = h["res"]["multi_pred_test"]
    e = h["y_test"].to_numpy() - pred
    area = h["X_test"]["area_m2"].to_numpy()
    k = int(np.argmax(area))
    others = np.arange(len(e)) != k
    fig, ax = new(4.6, 2.7)
    ax.axhline(0, color=MUTED, lw=1.2, ls="--")
    ax.scatter(pred[others], e[others], s=16, color=BLUE, alpha=0.6, linewidths=0, label=f"{int(others.sum())} căn khác")
    ax.scatter([pred[k]], [e[k]], s=60, marker="s", color=ORANGE, label=f"căn rộng nhất, {vn(area[k], 0)} m²")
    ax.text(pred[k] - 0.5, e[k], f"thật {vn(h['y_test'].to_numpy()[k], 1)}, đoán {vn(pred[k], 1)}",
            fontsize=10.5, color=INK, va="center", ha="right")
    ax.set_xlim(0, float(np.ceil(pred.max() + 1.5)))
    lim = float(np.ceil(np.abs(e).max() * 2 + 1)) / 2
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Giá đoán (tỷ đồng)")
    ax.set_ylabel("Phần dư (tỷ)")
    ax.legend(loc="upper right", fontsize=10.5, frameon=False)
    save(fig, G, "linreg-resid", largest_area=float(area[k]), largest_true=float(h["y_test"].to_numpy()[k]),
         largest_pred=round(float(pred[k]), 3), largest_resid=round(float(e[k]), 3),
         resid_max=round(float(e.max()), 3), resid_min=round(float(e.min()), 3), abs_max=round(float(np.abs(e).max()), 3))


# ---------------------------------------------------------------- ml-05 polynomial degree

# Same points as POLY_TRAIN_PTS and POLY_VAL_PTS in src/visualizations/MLPlaygrounds.tsx.
POLY_TRAIN = [(-1.0, 1.15), (-0.72, 0.42), (-0.42, 0.28), (-0.12, -0.08), (0.15, 0.14), (0.45, 0.12), (0.75, 0.72), (1.0, 0.88)]
POLY_VAL = [(-0.86, 0.74), (-0.28, 0.08), (0.28, 0.08), (0.88, 0.77)]


def poly_fit(pts, degree: int, lam: float = 1e-6) -> np.ndarray:
    """Port of fitPolynomialRidge1D (src/visualizations/math/ml.ts): normal equations, lambda off the intercept."""
    X = np.array([[x ** k for k in range(degree + 1)] for x, _ in pts])
    y = np.array([v for _, v in pts])
    A = X.T @ X
    idx = np.arange(1, degree + 1)
    A[idx, idx] += lam
    return np.linalg.solve(A, X.T @ y)


def poly_mse(c: np.ndarray, pts) -> float:
    return float(np.mean([(y - np.polyval(c[::-1], x)) ** 2 for x, y in pts]))


@figure(G)
def poly_degrees_fig() -> None:
    """Degree 1, 2 and 7 on the playground's eight training points; four new points show who generalises."""
    fig, axes = new(4.6, 2.05, ncols=3, sharey=True)
    xs = np.linspace(-1.05, 1.05, 300)
    meta = {}
    for ax, deg, label in zip(axes, (1, 2, 7), ("Bậc 1", "Bậc 2", "Bậc 7")):
        c = poly_fit(POLY_TRAIN, deg)
        tr, va = poly_mse(c, POLY_TRAIN), poly_mse(c, POLY_VAL)
        meta[f"deg{deg}"] = {"train_mse": round(tr, 4), "val_mse": round(va, 4), "coef": [round(float(v), 3) for v in c]}
        ax.plot(xs, np.polyval(c[::-1], xs), color=INK, lw=1.8)
        ax.scatter(*zip(*POLY_TRAIN), s=26, color=BLUE, zorder=3, label="điểm đã học")
        ax.scatter(*zip(*POLY_VAL), s=30, marker="s", color=ORANGE, zorder=3, label="điểm mới")
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-0.45, 1.55)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label, fontsize=12)
        ax.text(0.5, -0.1, f"lỗi học {vn(tr, 3)}\nlỗi mới {vn(va, 3)}", transform=ax.transAxes, ha="center", va="top", fontsize=10.5)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.65, -0.4), ncol=2, fontsize=10.5, frameon=False)
    save(fig, G, "poly-degrees", **meta)


@figure(G)
def poly_curve_fig() -> None:
    """5-fold CV error by polynomial degree on medical_insurance.csv, from the ml-05 example."""
    ns = example("ml-fundamentals", "ml-05")
    _, X_train, _, y_train, _ = ns["load_and_split_insurance"]()
    vc = ns["compute_poly_validation_curve"](X_train, y_train)
    out = recorded_stdout("ml-fundamentals", "ml-05")
    rows = {tuple(line.split()) for line in out.splitlines()}
    for _, r in vc.iterrows():
        if r["degree"] <= 3:  # degrees 4 and 5 have more columns than rows, their digits are not stable
            key = (str(int(r["degree"])), f"{r['cv_train_rmse']:.4f}", f"{r['cv_val_rmse']:.4f}", f"{r['cv_val_std']:.4f}")
            assert key in rows, key
    deg = vc["degree"].to_numpy()
    tr = vc["cv_train_rmse"].to_numpy()
    va = vc["cv_val_rmse"].to_numpy()
    fig, ax = new(4.6, 2.8)
    ax.plot(deg, tr, color=BLUE, marker="o", lw=2, label="trên phần đã học")
    shown = va < 6
    ax.plot(deg[shown], va[shown], color=ORANGE, marker="s", lw=2, label="trên phần để kiểm tra")
    top = 5.2
    ax.annotate(f"bậc 5: {vn(va[-1], 0)}", xy=(4.96, top - 0.08), xytext=(3.9, top - 0.6), fontsize=10.5, color=ORANGE,
                ha="right", va="center", arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2))
    ax.plot([4, 5], [va[3], top], color=ORANGE, lw=2, ls=":")
    best = int(deg[np.argmin(va)])
    ax.axvline(best, color=GRID, lw=6, zorder=0)
    ax.set_xticks(deg)
    ax.set_xlim(0.7, 5.3)
    ax.set_ylim(0, top)
    ax.set_xlabel("Bậc đa thức")
    ax.set_ylabel("RMSE (triệu đồng)")
    ax.legend(loc="lower left", fontsize=10.5, frameon=False)
    save(fig, G, "poly-curve", degrees=deg.tolist(), train_rmse=tr.tolist(), val_rmse=va.tolist(), best=best)


# ---------------------------------------------------------------- ml-06 logistic regression

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


_CHURN: dict = {}


def churn_model() -> dict:
    """The ml-06 split and fitted pipeline, built by the example's own functions."""
    if not _CHURN:
        ns = example("ml-fundamentals", "ml-06")
        _, X_train, X_test, y_train, y_test = ns["load_and_split_churn"]()
        pipe = ns["build_logistic_pipeline"](C=1.0).fit(X_train, y_train)
        coef = dict(zip(pipe[0].get_feature_names_out(), pipe[-1].coef_[0]))
        out = recorded_stdout("ml-fundamentals", "ml-06")
        key = "cat__contract_type_Month-to-month"
        assert f"{key}         {coef[key]:.4f}" in out
        _CHURN.update(ns=ns, X_test=X_test, y_test=y_test, pipe=pipe, coef=coef, out=out)
    return _CHURN


@figure(G)
def logit_sigmoid_fig() -> None:
    """The sigmoid, and one customer moved along it by switching from a one-year to a monthly contract."""
    coef = churn_model()["coef"]
    dz = coef["cat__contract_type_Month-to-month"] - coef["cat__contract_type_One year"]
    z0 = math.log(1 / 3)  # a customer at 25%: odds 1 to 3
    z1 = z0 + dz
    p0, p1 = float(sigmoid(z0)), float(sigmoid(z1))
    fig, ax = new(4.6, 2.7)
    zs = np.linspace(-6, 6, 300)
    ax.plot(zs, sigmoid(zs), color=INK, lw=2)
    ax.axhline(0.5, color=GRID, lw=1, zorder=0)
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    ax.scatter([z0], [p0], s=70, color=BLUE, zorder=4)
    ax.scatter([z1], [p1], s=70, marker="s", color=ORANGE, zorder=4)
    ax.annotate("", xy=(z1 - 0.12, p1 - 0.02), xytext=(z0 + 0.12, p0 + 0.01),
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.4, connectionstyle="arc3,rad=-0.35"))
    ax.text(z0 - 0.3, p0 + 0.02, f"hợp đồng một năm\np = {vn(p0, 2)}", ha="right", va="bottom", fontsize=10.5, color=BLUE)
    ax.text(z1 + 0.35, p1 - 0.05, f"đổi sang theo tháng\nz + {vn(dz, 2)}, p = {vn(p1, 2)}", ha="left", va="top", fontsize=10.5, color=ORANGE)
    ax.set_xlim(-6, 6)
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
    ax.set_xlabel("điểm z = b + w₁x₁ + w₂x₂ + ...")
    ax.set_ylabel("xác suất rời đi")
    save(fig, G, "logit-sigmoid", z0=round(z0, 4), p0=round(p0, 4), dz=round(float(dz), 4), z1=round(z1, 4), p1=round(p1, 4))


@figure(G)
def logit_threshold_fig() -> None:
    """Test-set churn probabilities of the ml-06 model, split by the true label, with thresholds 0,5 and 0,3."""
    m0 = churn_model()
    ns, y_test, out = m0["ns"], m0["y_test"], m0["out"]
    prob = m0["pipe"].predict_proba(m0["X_test"])[:, 1]
    y = y_test.to_numpy()
    stats = {}
    t_best = float(next(l for l in out.splitlines() if l.startswith("Ngưỡng tốt nhất trên OOF Train")).split("=")[-1])
    for t, tag in ((0.5, "Default (tau=0.50)"), (t_best, f"Tuned OOF (tau={t_best:.2f})")):
        m = ns["evaluate_at_threshold"](y_test, prob, t)
        line = next(l for l in out.splitlines() if tag in l)
        assert f"{m['recall']:.4f}" in line and f"{m['precision']:.4f}" in line, (tag, m)
        caught = int(((prob >= t) & (y == 1)).sum())
        alarms = int(((prob >= t) & (y == 0)).sum())
        stats[t] = (caught, alarms)
    rng = np.random.default_rng(0)  # vertical jitter only, so dots do not hide each other
    fig, ax = new(4.6, 2.6)
    for row, label, colour, marker in ((1, 0, BLUE, "o"), (0, 1, ORANGE, "s")):
        sel = y == label
        ax.scatter(prob[sel], row + rng.uniform(-0.28, 0.28, sel.sum()), s=16, color=colour, marker=marker,
                   alpha=0.75, linewidths=0)
    handles = []
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    for t, ls in ((0.5, "-"), (t_best, "--")):
        c, a = stats[t]
        handles.append(ax.axvline(t, color=INK, lw=1.4, ls=ls, label=f"ngưỡng {vn(t, 2)}: bắt {c}/{n_pos}, báo nhầm {a}"))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=10.5, frameon=False, handlelength=2.2)
    ax.set_yticks([1, 0], [f"ở lại ({n_neg})", f"rời đi ({n_pos})"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,5", "0,75", "1"])
    ax.set_xlabel("xác suất rời đi mô hình đưa ra")
    save(fig, G, "logit-threshold", tuned_threshold=t_best, caught_05=stats[0.5][0], alarms_05=stats[0.5][1],
         caught_tuned=stats[t_best][0], alarms_tuned=stats[t_best][1])


# ---------------------------------------------------------------- ml-08 naive Bayes

NB_REVIEW = "giao nhanh nhung hang loi"


def nb_counts() -> dict:
    """Word counts per class on the ml-08 training split (single words, as the hand calculation uses)."""
    import pandas as pd
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import MultinomialNB

    ns = example("ml-fundamentals", "ml-08")
    df = pd.read_csv(ns["DATA_PATH"])
    X_tr, _, y_tr, _ = train_test_split(df["text"], df["sentiment"], test_size=0.20, stratify=df["sentiment"], random_state=ns["SEED"])
    vec = CountVectorizer().fit(X_tr)
    X = vec.transform(X_tr)
    y = y_tr.to_numpy()
    vocab = list(vec.get_feature_names_out())
    cnt = {c: np.asarray(X[y == c].sum(axis=0)).ravel() for c in (0, 1)}
    clf = MultinomialNB(alpha=1.0).fit(X, y)
    return {"vec": vec, "vocab": vocab, "cnt": cnt, "clf": clf, "docs": {c: int((y == c).sum()) for c in (0, 1)}}


def nb_ratio(d: dict, word: str) -> float:
    V = len(d["vocab"])
    i = d["vocab"].index(word)
    p1 = (d["cnt"][1][i] + 1) / (d["cnt"][1].sum() + V)
    p0 = (d["cnt"][0][i] + 1) / (d["cnt"][0].sum() + V)
    return float(p1 / p0)


@figure(G)
def nb_words_fig() -> None:
    """How much each word of one review multiplies the odds of 'tích cực', by hand and checked against MultinomialNB."""
    d = nb_counts()
    words = [w for w in NB_REVIEW.split() if w in d["vocab"]]
    assert words == ["giao", "nhanh", "hang", "loi"], words  # "nhung" never appears in training, so it is skipped
    ratios = [nb_ratio(d, w) for w in words]
    prior = d["docs"][1] / d["docs"][0]
    odds = prior * float(np.prod(ratios))
    p_hand = odds / (1 + odds)
    p_lib = float(d["clf"].predict_proba(d["vec"].transform([NB_REVIEW]))[0, 1])
    assert abs(p_hand - p_lib) < 1e-12, (p_hand, p_lib)
    fig, ax = new(4.6, 2.5)
    ys = np.arange(len(words))[::-1]
    for y, w, r in zip(ys, words, ratios):
        colour = BLUE if r > 1 else ORANGE
        ax.barh(y, math.log10(r), height=0.55, color=colour)
        ax.text(math.log10(r) + (0.04 if r > 1 else -0.04), y, f"× {vn(r, 2)}", va="center",
                ha="left" if r > 1 else "right", fontsize=11, color=INK)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(ys, words, fontsize=12)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ticks = [0.01, 0.1, 1, 10]
    ax.set_xticks([math.log10(t) for t in ticks], ["0,01", "0,1", "1", "10"])
    ax.set_xlim(-2.1, 1.35)
    ax.set_xlabel("nhân tỉ số tích cực / tiêu cực với")
    ax.text(-2.05, ys[0] + 0.62, "← kéo về tiêu cực", fontsize=10.5, color=ORANGE, va="bottom")
    ax.text(0.06, ys[0] + 0.62, "kéo về tích cực →", fontsize=10.5, color=BLUE, va="bottom", ha="left")
    ax.set_ylim(-0.6, len(words) - 0.1)
    save(fig, G, "nb-words", words=words, ratios=[round(r, 4) for r in ratios], odds=round(odds, 4), p_pos=round(p_hand, 4),
         counts={w: [int(d["cnt"][1][d["vocab"].index(w)]), int(d["cnt"][0][d["vocab"].index(w)])] for w in words},
         totals=[int(d["cnt"][1].sum()), int(d["cnt"][0].sum())], vocab=len(d["vocab"]))


@figure(G)
def nb_gauss_fig() -> None:
    """GaussianNB's view of one feature: a normal curve per class, fitted on the ml-08 breast cancer split."""
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import GaussianNB

    data = load_breast_cancer()
    X_tr, _, y_tr, _ = train_test_split(data.data, data.target, test_size=0.20, stratify=data.target, random_state=42)
    j = list(data.feature_names).index("mean radius")
    clf = GaussianNB().fit(X_tr, y_tr)
    xs = np.linspace(5, 30, 400)
    x0 = 15.0
    fig, ax = new(4.6, 2.6)
    dens = {}
    for c, label, colour, ls in ((1, "lành tính", BLUE, "-"), (0, "ác tính", ORANGE, "--")):
        mu, var = clf.theta_[c, j], clf.var_[c, j]
        f = np.exp(-(xs - mu) ** 2 / (2 * var)) / math.sqrt(2 * math.pi * var)
        ax.plot(xs, f, color=colour, lw=2.2, ls=ls, label=f"{label}: trung bình {vn(mu, 1)}")
        dens[label] = float(np.exp(-(x0 - mu) ** 2 / (2 * var)) / math.sqrt(2 * math.pi * var))
        ax.scatter([x0], [dens[label]], s=50, color=colour, marker="o" if c == 1 else "s", zorder=4)
    ax.plot([x0, x0], [0, max(dens.values()) * 1.35], color=MUTED, lw=1, ls=":")
    ax.set_xlabel("bán kính trung bình của khối u")
    ax.set_ylabel("mật độ")
    ax.set_yticks([])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.4)
    ax.legend(loc="upper right", fontsize=10.5, frameon=False)
    save(fig, G, "nb-gauss", x0=x0, density={k: round(v, 4) for k, v in dens.items()},
         train_counts={"benign": int((y_tr == 1).sum()), "malignant": int((y_tr == 0).sum())},
         means={"benign": round(float(clf.theta_[1, j]), 3), "malignant": round(float(clf.theta_[0, j]), 3)})


# ---------------------------------------------------------------- ml-10 decision tree

def _tree_box(ax, x, y, text, face, w=0.21, h=0.17, size=10.5):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.02",
                                fc=face, ec="none"))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.25)


@figure(G)
def tree_top_fig() -> None:
    """Top two levels of the ml-10 tree (min_samples_leaf=10), with customer counts per node from the training split."""
    from sklearn.tree import DecisionTreeClassifier

    ns = example("ml-fundamentals", "ml-10")
    _, X_train, _, y_train, _ = ns["load_and_split_churn"]()
    pipe = ns["build_tree_pipeline"](DecisionTreeClassifier(max_depth=2, min_samples_leaf=10, random_state=ns["SEED"])).fit(X_train, y_train)
    tree = pipe.named_steps["model"].tree_
    names = list(pipe.named_steps["prep"].get_feature_names_out())
    root, left, right = 0, tree.children_left[0], tree.children_right[0]
    splits = {n: (names[tree.feature[n]], round(float(tree.threshold[n]), 2)) for n in (root, left, right)}
    assert splits[root] == ("cat__contract_type_Month-to-month", 0.5), splits

    def question(node: int) -> str:
        feat, thr = splits[node]
        if feat == "cat__contract_type_Month-to-month":
            return "Hợp đồng dài hạn?"
        if feat == "num__tenure_months":
            return f"Dùng ≤ {int(thr)} tháng?"
        if feat == "num__monthly_fee":
            return f"Cước tháng ≤ {vn(thr, 0)}?"
        if feat == "num__support_tickets":
            return f"Gọi hỗ trợ ≤ {int(thr)} lần?"
        raise AssertionError(f"no wording for split {feat} <= {thr}")
    leaf_of = pipe.named_steps["model"].apply(pipe.named_steps["prep"].transform(X_train))
    path = pipe.named_steps["model"].decision_path(pipe.named_steps["prep"].transform(X_train))
    y = y_train.to_numpy()

    def stats(node):
        rows = path[:, node].toarray().ravel().astype(bool)
        return int(rows.sum()), int(y[rows].sum())

    fig, ax = new(4.0, 3.0)  # narrow on purpose: phones scale the image down less, so the box text stays readable
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    pos = {root: (0.5, 0.86), left: (0.25, 0.54), right: (0.75, 0.54)}
    leaves = {tree.children_left[left]: (0.125, 0.16), tree.children_right[left]: (0.375, 0.16),
              tree.children_left[right]: (0.625, 0.16), tree.children_right[right]: (0.875, 0.16)}
    questions = {n: question(n) for n in (root, left, right)}
    meta = {}
    for node, (x, y0) in {**pos, **leaves}.items():
        n, churn = stats(node)
        meta[int(node)] = [n, churn]
        rate = pct(churn / n, 0)
        if node in pos:
            _tree_box(ax, x, y0, f"{questions[node]}\n{n} khách, {rate} rời", "#eeeae3", w=0.46 if node == root else 0.43, h=0.17)
        else:
            face = ORANGE_TINT if churn / n > 0.5 else BLUE_TINT
            _tree_box(ax, x, y0, f"{n} khách\n{rate} rời", face, w=0.225, h=0.18, size=10)
    for parent, kids in ((root, (left, right)), (left, (tree.children_left[left], tree.children_right[left])),
                         (right, (tree.children_left[right], tree.children_right[right]))):
        px, py = pos[parent]
        for kid, word in zip(kids, ("có", "không")):
            kx, ky = {**pos, **leaves}[kid]
            ax.plot([px, kx], [py - 0.08, ky + 0.09], color=MUTED, lw=1.2, zorder=0)
            ax.text((px + kx) / 2 + (-0.03 if kx < px else 0.03), (py + ky) / 2 + 0.01, word, ha="right" if kx < px else "left",
                    fontsize=10.5, color=MUTED)
    assert len(set(leaf_of)) == 4
    save(fig, G, "tree-top", nodes=meta, splits={int(k): v for k, v in splits.items()})


@figure(G)
def tree_depth_fig() -> None:
    """Train and test accuracy of the ml-10 tree for max_depth 1 to 20, checked against the example's table."""
    from sklearn.metrics import accuracy_score
    from sklearn.tree import DecisionTreeClassifier

    ns = example("ml-fundamentals", "ml-10")
    _, X_train, X_test, y_train, y_test = ns["load_and_split_churn"]()
    out = recorded_stdout("ml-fundamentals", "ml-10")
    depths = list(range(1, 21))
    tr, te = [], []
    for d in depths:
        pipe = ns["build_tree_pipeline"](DecisionTreeClassifier(max_depth=d, random_state=ns["SEED"])).fit(X_train, y_train)
        tr.append(float(accuracy_score(y_train, pipe.predict(X_train))))
        te.append(float(accuracy_score(y_test, pipe.predict(X_test))))
    line3 = next(l for l in out.splitlines() if l.strip().startswith("max_depth=3 "))
    assert f"{tr[2]:.4f}    {te[2]:.4f}" in line3, line3
    line_free = next(l for l in out.splitlines() if "Unconstrained" in l)
    free_depth = int(line_free.split(")")[1].split()[0])
    assert f"{tr[-1]:.4f}    {te[-1]:.4f}" in line_free and free_depth <= 20, line_free
    fig, ax = new(4.6, 2.7)
    ax.plot(depths, tr, color=BLUE, marker="o", ms=4, lw=2, label="trên dữ liệu đã học")
    ax.plot(depths, te, color=ORANGE, marker="s", ms=4, lw=2, label="trên 160 khách mới")
    ax.set_xticks([1, 3, 5, 10, 15, 20])
    y_lo = float(np.floor(min(tr + te) * 10) / 10)
    ax.set_ylim(y_lo, 1.02)
    ticks = [round(v, 1) for v in np.arange(y_lo, 1.001, 0.1)]
    ax.set_yticks(ticks, [f"{round(v * 100)}%" for v in ticks])
    ax.set_xlabel("độ sâu tối đa (max_depth)")
    ax.set_ylabel("đoán đúng")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.5), fontsize=10.5, frameon=False)
    save(fig, G, "tree-depth", free_depth=free_depth, train=[round(v, 4) for v in tr], test=[round(v, 4) for v in te])


# ---------------------------------------------------------------- ml-11 random forest

def _curved_arrays(n: int, seed: int):
    pts = curved_dataset(n, seed)
    X = np.array([[x, y] for x, y, _ in pts])
    y = np.array([1 if lab == "A" else 0 for _, _, lab in pts])
    return X, y


def _forest():
    from sklearn.ensemble import RandomForestClassifier

    X, y = _curved_arrays(60, 3)
    Xt, yt = _curved_arrays(200, 99)
    rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X, y)
    return X, y, Xt, yt, rf


def _regions(ax, predict, X, y, title):
    from matplotlib.colors import ListedColormap

    xs = np.linspace(0, 10, 160)
    gx, gy = np.meshgrid(xs, xs)
    grid = predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    ax.imshow(grid, origin="lower", extent=(0, 10, 0, 10), cmap=ListedColormap([ORANGE_TINT, BLUE_TINT]), interpolation="nearest")
    cx = np.linspace(0, 10, 200)
    ax.plot(cx, 5 + 2.2 * np.sin(cx / 1.6), color=MUTED, lw=1.1, ls="--")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=16, color=BLUE, edgecolor="white", linewidth=0.5, zorder=3)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=16, marker="s", color=ORANGE, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11, loc="left")


@figure(G)
def rf_trees_fig() -> None:
    """Three trees of one random forest and the vote of all 200, on the KNN lesson's seeded data."""
    X, y, Xt, yt, rf = _forest()
    fig, axes = new(4.6, 4.75, nrows=2, ncols=2)
    meta = {}
    for ax, k in zip(axes.ravel()[:3], range(3)):
        tree = rf.estimators_[k]
        acc = float(np.mean(tree.predict(Xt) == yt))
        meta[f"tree{k + 1}"] = round(acc, 3)
        _regions(ax, lambda Z, t=tree: t.predict(Z).astype(int), X, y, f"Cây {k + 1}: đúng {pct(acc, 0)}")
    acc = float(rf.score(Xt, yt))
    meta["forest"] = round(acc, 3)
    _regions(axes[1, 1], lambda Z: rf.predict(Z), X, y, f"Cả 200 cây: đúng {pct(acc, 0)}")
    fig.subplots_adjust(wspace=0.08, hspace=0.18)
    save(fig, G, "rf-trees", **meta, data="curvedDataset(60, 3) để học, curvedDataset(200, 99) để đo, RandomForestClassifier(200, random_state=0)")


@figure(G)
def rf_ntrees_fig() -> None:
    """Accuracy on 200 new points when the forest votes with its first m trees."""
    X, y, Xt, yt, rf = _forest()
    ms = np.arange(1, 201)
    probs = np.cumsum([t.predict_proba(Xt)[:, 1] for t in rf.estimators_], axis=0) / ms[:, None]
    acc = ((probs > 0.5).astype(int) == yt).mean(axis=1)
    assert abs(acc[-1] - rf.score(Xt, yt)) < 1e-12
    fig, ax = new(4.6, 2.5)
    ax.plot(ms, acc, color=BLUE, lw=2)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100, 200], ["1", "3", "10", "30", "100", "200"])
    ax.set_ylim(0.7, 0.95)
    ax.set_yticks([0.7, 0.8, 0.9], ["70%", "80%", "90%"])
    ax.set_xlabel("số cây cùng bỏ phiếu")
    ax.set_ylabel("đúng trên 200 điểm mới")
    save(fig, G, "rf-ntrees", acc_1=round(float(acc[0]), 3), acc_10=round(float(acc[9]), 3), acc_200=round(float(acc[-1]), 3))


# ---------------------------------------------------------------- ml-15 SVM

# Same points as SVM_POINTS in src/visualizations/MLPlaygrounds.tsx.
SVM_POINTS = [(1.0, 1.0, -1), (1.4, 2.0, -1), (2.0, 1.2, -1), (2.3, 2.4, -1), (3.6, 3.4, 1), (4.0, 4.4, 1), (4.4, 3.6, 1), (4.8, 4.8, 1)]


@figure(G)
def svm_margin_fig() -> None:
    """Hard-margin linear SVM on the playground's eight points: two support vectors, margin = their distance."""
    from sklearn.svm import SVC

    X = np.array([[a, b] for a, b, _ in SVM_POINTS])
    y = np.array([c for *_, c in SVM_POINTS])
    m = SVC(kernel="linear", C=1e6).fit(X, y)
    w, b = m.coef_[0], float(m.intercept_[0])
    sv = m.support_vectors_
    margin = 2 / float(np.linalg.norm(w))
    assert len(sv) == 2 and abs(margin - float(np.linalg.norm(sv[0] - sv[1]))) < 1e-5
    fig, ax = new(4.0, 3.4)
    xs = np.linspace(0.3, 5.5, 10)
    for off, ls, lw in ((0, "-", 2), (1, "--", 1.2), (-1, "--", 1.2)):
        ax.plot(xs, (off - b - w[0] * xs) / w[1], color=INK, ls=ls, lw=lw)
    neg, pos = y == -1, y == 1
    ax.scatter(X[pos, 0], X[pos, 1], s=60, color=BLUE, zorder=3, label="nhãn +1")
    ax.scatter(X[neg, 0], X[neg, 1], s=60, marker="s", color=ORANGE, zorder=3, label="nhãn −1")
    ax.scatter(sv[:, 0], sv[:, 1], s=230, facecolors="none", edgecolors=INK, linewidths=1.4, zorder=4)
    ax.annotate("", xy=sv[1], xytext=sv[0], arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.3))
    mid = (sv[0] + sv[1]) / 2
    ax.annotate(f"lề {vn(margin, 2)}", xy=(mid[0] - 0.05, mid[1] + 0.02), xytext=(1.95, 3.35), fontsize=11, color=INK, ha="right",
                va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    ax.set_xlim(0.5, 5.3)
    ax.set_ylim(0.5, 5.3)
    ax.set_aspect("equal")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=10.5, frameon=False)
    save(fig, G, "svm-margin", w=[round(float(v), 4) for v in w], b=round(b, 4), margin=round(margin, 4),
         support_vectors=sv.round(2).tolist())


@figure(G)
def svm_gamma_fig() -> None:
    """RBF SVM with gamma 0,1 and 10 on the KNN lesson's seeded data; support vectors ringed."""
    from sklearn.svm import SVC

    X, y = _curved_arrays(60, 3)
    Xt, yt = _curved_arrays(200, 99)
    for g in (0.1, 10):
        m = SVC(kernel="rbf", gamma=g, C=1.0).fit(X, y)
        fig, ax = new(3.0, 3.25)
        tr, te = float(m.score(X, y)), float(m.score(Xt, yt))
        _regions(ax, lambda Z: m.predict(Z), X, y, f"gamma = {vn(g, 1)}")
        ax.scatter(m.support_vectors_[:, 0], m.support_vectors_[:, 1], s=60, facecolors="none", edgecolors=INK, linewidths=0.8, zorder=4)
        ax.set_title(f"gamma = {vn(g, 1)}\n{len(m.support_)} vectơ hỗ trợ", fontsize=11, loc="left")
        save(fig, G, f"svm-gamma-{str(g).replace('.', '')}", gamma=g, C=1.0, train_acc=round(tr, 3), test_acc=round(te, 3),
             n_support=int(len(m.support_)))


# ---------------------------------------------------------------- ml-13 gradient boosting

def boost_toy():
    """40 seeded points on a wavy trend, used only to show boosting stages."""
    rng = np.random.default_rng(13)
    x = np.sort(rng.uniform(0, 10, 40))
    y = 3 * np.sin(x / 1.5) + 0.3 * x + rng.normal(0, 0.6, 40)
    return x, y


@figure(G)
def boost_stages_fig() -> None:
    """Gradient boosting with depth-2 trees and learning rate 0,3 after 0, 1, 5 and 50 trees."""
    from sklearn.ensemble import GradientBoostingRegressor

    x, y = boost_toy()
    gbr = GradientBoostingRegressor(n_estimators=50, learning_rate=0.3, max_depth=2, random_state=0).fit(x[:, None], y)
    xs = np.linspace(0, 10, 400)
    stages = list(gbr.staged_predict(xs[:, None]))
    stages_train = list(gbr.staged_predict(x[:, None]))
    fig, axes = new(4.6, 3.9, nrows=2, ncols=2, sharex=True, sharey=True)
    meta = {}
    for ax, m in zip(axes.ravel(), (0, 1, 5, 50)):
        if m == 0:
            curve = np.full_like(xs, y.mean())
            fit = np.full_like(y, y.mean())
        else:
            curve, fit = stages[m - 1], stages_train[m - 1]
        rmse = float(np.sqrt(np.mean((y - fit) ** 2)))
        meta[f"m{m}"] = round(rmse, 3)
        for xi, yi, fi in zip(x, y, fit):
            ax.plot([xi, xi], [yi, fi], color=GRID, lw=1, zorder=1)
        ax.scatter(x, y, s=14, color=BLUE, zorder=3)
        ax.plot(xs, curve, color=ORANGE, lw=2, zorder=2)
        ax.set_title(f"{m} cây: sai {vn(rmse, 2)}", fontsize=11, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.subplots_adjust(wspace=0.06, hspace=0.25)
    save(fig, G, "boost-stages", rmse_train=meta, data="40 điểm tự sinh, seed 13; GradientBoostingRegressor(lr=0.3, max_depth=2)")


@figure(G)
def boost_lr_fig() -> None:
    """Test RMSE after each tree for three learning rates on medical_insurance.csv (ml-13 pipeline)."""
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.metrics import root_mean_squared_error

    ns = example("ml-fundamentals", "ml-13")
    _, X_train, X_test, y_train, y_test = ns["load_and_split_insurance"]()
    out = recorded_stdout("ml-fundamentals", "ml-13")
    fig, ax = new(4.6, 2.8)
    meta = {}
    for lr, colour, marker, ls in ((0.5, ORANGE, "s", "-"), (0.1, MUTED, None, "--"), (0.05, BLUE, "o", "-")):
        pipe = ns["build_insurance_pipeline"](GradientBoostingRegressor(n_estimators=150, learning_rate=lr, max_depth=3,
                                                                         random_state=ns["SEED"])).fit(X_train, y_train)
        Xp = pipe.named_steps["prep"].transform(X_test)
        rmse = [float(root_mean_squared_error(y_test, p)) for p in pipe.named_steps["model"].staged_predict(Xp)]
        line = next(l for l in out.splitlines() if l.strip().startswith(f"lr={lr:.2f}, M=150, depth=3"))
        assert f"{rmse[-1]:.4f}" in line, (lr, rmse[-1], line)
        best = int(np.argmin(rmse))
        meta[f"lr{lr}"] = {"final": round(rmse[-1], 4), "best": round(rmse[best], 4), "best_trees": best + 1}
        ax.plot(np.arange(1, 151), rmse, color=colour, ls=ls, lw=2, label=f"learning_rate = {vn(lr, 2)}")
        ax.scatter([best + 1], [rmse[best]], s=40, color=colour, marker=marker or "o", zorder=4)
    ax.set_ylim(1.8, 6)
    ax.set_xlabel("số cây")
    ax.set_ylabel("RMSE kiểm tra (triệu)")
    ax.legend(loc="upper right", fontsize=10.5, frameon=False)
    save(fig, G, "boost-lr", **meta)


# ---------------------------------------------------------------- ml-16 ridge and lasso

@figure(G)
def reg_paths_fig() -> None:
    """Coefficients of Ridge and Lasso as alpha grows, on the ml-16 housing pipeline (scaled)."""
    from sklearn.linear_model import Lasso, Ridge

    ns = example("ml-fundamentals", "ml-16")
    _, X_train, _, y_train, _ = ns["load_and_split_housing"]()
    num = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    prep = ns["build_preprocessor"](num, ["district", "condition"], scale_num=True).fit(X_train)
    Z = prep.transform(X_train)
    names = list(prep.get_feature_names_out())
    y = y_train.to_numpy()
    hi = {"num__area_m2": ("diện tích", BLUE), "num__distance_km": ("khoảng cách", ORANGE)}
    out = recorded_stdout("ml-fundamentals", "ml-16")
    ridge10 = Ridge(alpha=10.0).fit(Z, y)
    assert f"{np.linalg.norm(ridge10.coef_):.4f}" in next(l for l in out.splitlines() if "Ridge(alpha=10)" in l)
    lasso05 = Lasso(alpha=0.05, max_iter=5000, random_state=42).fit(Z, y)
    assert int(np.sum(np.abs(lasso05.coef_) > 1e-6)) == 10
    meta = {}
    for kind, alphas, model, used in (("ridge", np.logspace(-2, 4, 80), lambda a: Ridge(alpha=a), 10.0),
                                      ("lasso", np.logspace(-3, 0.3, 80), lambda a: Lasso(alpha=a, max_iter=20000), 0.05)):
        coefs = np.array([model(a).fit(Z, y).coef_ for a in alphas])
        fig, ax = new(3.0, 2.9)
        for j, name in enumerate(names):
            if name not in hi:
                ax.plot(alphas, coefs[:, j], color="#c9c3b8", lw=1)
        for j, name in enumerate(names):
            if name in hi:
                label, colour = hi[name]
                ax.plot(alphas, coefs[:, j], color=colour, lw=2.4, ls="-" if colour == BLUE else "--", label=label)
        ax.axhline(0, color=INK, lw=0.8)
        ax.axvline(used, color=MUTED, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("alpha")
        ax.set_ylabel("hệ số")
        ax.set_title("Ridge" if kind == "ridge" else "Lasso", loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=2, fontsize=10, frameon=False, handlelength=1.8)
        nz = [int(np.sum(np.abs(c) > 1e-6)) for c in coefs]
        meta[kind] = {"alpha_range": [float(alphas[0]), float(alphas[-1])], "nonzero_first": nz[0], "nonzero_last": nz[-1],
                      "alpha_marked": used}
        save(fig, G, f"reg-path-{kind}", **meta[kind], features=len(names))


@figure(G)
def reg_shrink_fig() -> None:
    """How Ridge and Lasso change one coefficient: Ridge halves it, Lasso subtracts 0,2 and stops at 0."""
    w = np.linspace(-1.2, 1.2, 400)
    ridge = w / 2
    lasso = np.sign(w) * np.maximum(np.abs(w) - 0.2, 0)
    fig, ax = new(4.0, 2.9)
    ax.plot(w, w, color=MUTED, lw=1.2, ls=":", label="không phạt")
    ax.plot(w, ridge, color=BLUE, lw=2.2, label="Ridge: chia đôi")
    ax.plot(w, lasso, color=ORANGE, lw=2.2, ls="--", label="Lasso: trừ 0,2")
    for x0 in (0.8, 0.1):
        ax.scatter([x0], [x0 / 2], s=40, color=BLUE, zorder=4)
        ax.scatter([x0], [max(x0 - 0.2, 0)], s=40, marker="s", color=ORANGE, zorder=4)
    ax.annotate("0,1 thành 0", xy=(0.1, 0), xytext=(0.15, -0.55), fontsize=10.5, color=ORANGE,
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1))
    ax.axhline(0, color=INK, lw=0.7)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_xlabel("hệ số khi không phạt")
    ax.set_ylabel("hệ số sau khi phạt")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ticks = [-1, -0.5, 0, 0.5, 1]
    ax.set_xticks(ticks, [vn(t, 1) for t in ticks])
    ax.set_yticks(ticks, [vn(t, 1) for t in ticks])
    ax.legend(loc="upper left", fontsize=10, frameon=False)
    save(fig, G, "reg-shrink", ridge_factor=0.5, lasso_shift=0.2, points={"0.8": [0.4, 0.6], "0.1": [0.05, 0.0]})


@figure(G)
def reg_collinear_fig() -> None:
    """Weights of area in m2 and the near-copy area in ft2 under OLS, RidgeCV and LassoCV (ml-16 experiment)."""
    ns = example("ml-fundamentals", "ml-16")
    _, X_train, X_test, y_train, y_test = ns["load_and_split_housing"]()
    df = ns["test_collinearity_and_noise"](X_train, y_train, X_test, y_test)
    out = recorded_stdout("ml-fundamentals", "ml-16")
    rows = {r["model"]: r for _, r in df.iterrows()}
    section = out.split("=== 4.")[1].splitlines()
    for name in ("OLS", "RidgeCV", "LassoCV"):
        line = next(l for l in section if l.split() and l.split()[0] == name)
        assert f"{rows[name]['w_area_m2']:.4f}" in line and f"{rows[name]['w_area_sqft']:.4f}" in line, (name, line)
    fig, ax = new(4.0, 2.7)
    groups = [("OLS", "Không phạt"), ("RidgeCV", "Ridge"), ("LassoCV", "Lasso")]
    for i, (key, label) in enumerate(groups):
        a, b = rows[key]["w_area_m2"], rows[key]["w_area_sqft"]
        ax.bar(i - 0.18, a, width=0.34, color=BLUE, label="cột m²" if i == 0 else None)
        ax.bar(i + 0.18, b, width=0.34, color=ORANGE, hatch="//", edgecolor="white", label="cột ft²" if i == 0 else None)
        for x, v in ((i - 0.18, a), (i + 0.18, b)):
            ax.text(x, v + (1.2 if v >= 0 else -1.2), vn(v, 1 if abs(v) > 10 else 2), ha="center", va="bottom" if v >= 0 else "top", fontsize=10.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(3), [g[1] for g in groups], fontsize=11.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(-36, 38)
    ax.set_ylabel("hệ số")
    ax.legend(loc="upper right", fontsize=10.5, frameon=False)
    save(fig, G, "reg-collinear", **{k: [float(rows[k]["w_area_m2"]), float(rows[k]["w_area_sqft"])] for k, _ in groups})


# ---------------------------------------------------------------- ml-01 what machine learning does

def _churn_split():
    from sklearn.model_selection import train_test_split
    ns = example("ml-fundamentals", "ml-01")
    dc = ns["load_csv"]("telecom_churn.csv")
    X, y = dc.drop(columns=["churn"]), dc["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    return ns, dc, X_te, y_te


def _ticket_jitter(n: int) -> np.ndarray:
    return np.random.default_rng(1).uniform(-0.28, 0.28, n)


@figure(G)
def ml_tasks_fig() -> None:
    """The same 800 customers with their churn label, the 600 houses with their price, and KMeans groups found without labels."""
    ns, dc, _, _ = _churn_split()
    dh = ns["load_csv"]("housing_prices.csv")
    out = recorded_stdout("ml-fundamentals", "ml-01")
    assert "telecom_churn.csv : shape=(800, 8)" in out and "housing_prices.csv: shape=(600, 9)" in out
    jit = _ticket_jitter(len(dc))
    t, k = dc["tenure_months"].to_numpy(), dc["support_tickets"].to_numpy() + jit

    fig, ax = new(3.2, 3.0)
    for lab, colour, marker, name in ((0, BLUE, "o", "ở lại"), (1, ORANGE, "s", "rời đi")):
        m = dc["churn"].to_numpy() == lab
        ax.scatter(t[m], k[m], s=11, color=colour, marker=marker, alpha=0.65, lw=0, label=name)
    ax.set_xlabel("số tháng đã dùng")
    ax.set_ylabel("số lần gọi hỗ trợ")
    ax.set_title("Phân loại: nhãn 0 hoặc 1", loc="left", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=10, frameon=False, markerscale=2)
    save(fig, G, "ml-task-cls", customers=len(dc), churn_share=float(dc["churn"].mean()), jitter="tickets ±0.28, seed 1")

    fig, ax = new(3.2, 3.0)
    ax.scatter(dh["area_m2"], dh["price_billion"], s=9, color=BLUE, alpha=0.55, lw=0, label="một căn nhà")
    ax.set_xlabel("diện tích (m²)")
    ax.set_ylabel("giá (tỷ đồng)")
    ax.set_title("Hồi quy: nhãn là một số", loc="left", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, fontsize=10, frameon=False, markerscale=2)
    save(fig, G, "ml-task-reg", houses=int(dh["area_m2"].notna().sum()))

    from sklearn.cluster import KMeans
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets"]
    Xs = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]).fit_transform(dc[cols])
    groups = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(Xs)
    summary = ns["explore_customer_clusters"](dc)
    for _, r in summary.iterrows():
        assert int(r["count"]) == int(np.sum(groups == r["cluster"]))
    fig, ax = new(3.2, 3.0)
    style = {0: (ORANGE, "s"), 1: (BLUE, "o"), 2: (MUTED, "^")}
    for g in (0, 1, 2):
        m = groups == g
        colour, marker = style[g]
        ax.scatter(t[m], k[m], s=11, color=colour, marker=marker, alpha=0.65, lw=0, label=f"cụm {g}")
    ax.set_xlabel("số tháng đã dùng")
    ax.set_ylabel("số lần gọi hỗ trợ")
    ax.set_title("Phân cụm: không có nhãn", loc="left", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=10, frameon=False, markerscale=2, handletextpad=0.2, columnspacing=0.8)
    save(fig, G, "ml-task-clu", sizes={int(r["cluster"]): int(r["count"]) for _, r in summary.iterrows()},
         churn_rate={int(r["cluster"]): float(r["churn_rate"]) for _, r in summary.iterrows()})


ML01_RULE = "contract_type == Month-to-month and tenure_months < 12"


@figure(G)
def ml_baseline_fig() -> None:
    """Accuracy on the 160 test customers: always 'stays', the hand rule fixed before looking, and the learned model."""
    ns, dc, X_te, y_te = _churn_split()
    pipe, metrics = ns["run_churn_baseline"](dc)
    out = recorded_stdout("ml-fundamentals", "ml-01")
    assert f"DummyClassifier Acc = {metrics['dummy_acc']:.4f}" in out and f"Acc = {metrics['test_acc']:.4f}" in out
    y = y_te.to_numpy()
    preds = {
        "Luôn đoán\nở lại": np.zeros_like(y),
        "Luật\nviết tay": ((X_te["contract_type"] == "Month-to-month") & (X_te["tenure_months"] < 12)).astype(int).to_numpy(),
        "Mô hình\nhọc": pipe.predict(X_te),
    }
    rows = []
    for name, p in preds.items():
        rows.append((name, int(np.sum(p == y)), int(np.sum((p == 1) & (y == 1)))))
    assert abs(rows[0][1] / len(y) - metrics["dummy_acc"]) < 1e-4 and abs(rows[2][1] / len(y) - metrics["test_acc"]) < 1e-4
    fig, ax = new(3.6, 2.6)
    colours = [MUTED, MUTED, BLUE]
    for i, (name, right, caught) in enumerate(rows):
        ax.barh(i, caught, color=colours[i], height=0.6)
        ax.text(caught + 0.8, i, f"bắt {caught}/{int(y.sum())}\nđúng {right}/{len(y)}", va="center", fontsize=11.5, linespacing=1.15)
    ax.set_yticks(range(3), [r[0] for r in rows], fontsize=12, linespacing=1.1)
    ax.invert_yaxis()
    ax.set_xlim(0, int(y.sum()))
    ax.set_xlabel(f"khách rời đi được phát hiện, trên {int(y.sum())}")
    ax.tick_params(axis="y", length=0)
    save(fig, G, "ml-baseline", rule=ML01_RULE, test=len(y), churned=int(y.sum()),
         rows=[{"name": n, "right": a, "caught": c} for n, a, c in rows])


# ---------------------------------------------------------------- ml-04 gradient descent variants

GD_X = np.array([[1.0], [2.0], [3.0]])
GD_Y = np.array([3.0, 5.0, 7.0])


@figure(G)
def gd_paths_fig() -> None:
    """One epoch on the three points of y = 2x + 1: one batch step against three SGD steps, on the MSE contours."""
    ns = example("ml-fundamentals", "ml-04")
    loss, grads = ns["mse_loss"], ns["mse_gradients"]
    out = recorded_stdout("ml-fundamentals", "ml-04")
    w, b = np.zeros(1), 0.0
    gw, gb = grads(GD_X, GD_Y, w, b)
    bgd = [(0.0, 0.0), (float(w[0] - 0.1 * gw[0]), float(b - 0.1 * gb))]
    assert f"w = {bgd[1][0]:.4f}, b = {bgd[1][1]:.4f}" in out
    sgd = [(0.0, 0.0)]
    w, b = np.zeros(1), 0.0
    for i in range(3):
        gw, gb = grads(GD_X[i:i + 1], GD_Y[i:i + 1], w, b)
        w, b = w - 0.1 * gw, b - 0.1 * gb
        sgd.append((float(w[0]), float(b)))
        assert f"bước {i + 1} (mẫu {i + 1}): grad_w = {gw[0]:.4f}, grad_b = {gb:.4f} -> w = {w[0]:.4f}, b = {b:.4f}" in out
    ww, bb = np.meshgrid(np.linspace(-0.4, 3.0, 300), np.linspace(-0.8, 2.6, 300))
    Z = np.mean((ww[..., None] * GD_X[:, 0] + bb[..., None] - GD_Y) ** 2, axis=-1)
    fig, ax = new(3.6, 3.4)
    ax.contour(ww, bb, Z, levels=[0.3, 1, 3, 8, 16, 27.67], colors="#cfc8bb", linewidths=1)
    ax.plot(*zip(*bgd), color=BLUE, lw=2.2, marker="o", ms=7, label="Batch GD: 1 bước")
    ax.plot(*zip(*sgd), color=ORANGE, lw=2.2, ls="--", marker="s", ms=6.5, label="SGD: 3 bước")
    ax.scatter([2], [1], marker="*", s=180, color=INK, zorder=5)
    ax.annotate("đích (2; 1)", xy=(2, 1), xytext=(2.05, 0.3), fontsize=11.5, color=INK)
    ax.annotate(f"MSE {vn(loss(GD_X, GD_Y, np.array([bgd[1][0]]), bgd[1][1]), 2)}", xy=bgd[1], xytext=(2.2, 1.5), fontsize=11.5, color=BLUE)
    ax.annotate(f"MSE {vn(loss(GD_X, GD_Y, np.array([sgd[3][0]]), sgd[3][1]), 2)}", xy=sgd[3], xytext=(0.85, 1.72), fontsize=11.5, color=ORANGE,
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1))
    ax.annotate("xuất phát\nMSE 27,67", xy=(0, 0), xytext=(0.1, -0.7), fontsize=11.5, color=MUTED)
    ax.set_xlabel("w")
    ax.set_ylabel("b")
    ax.set_xlim(-0.4, 3.0)
    ax.set_ylim(-0.8, 2.6)
    ax.set_xticks([0, 1, 2, 3], [vn(t) for t in (0, 1, 2, 3)])
    ax.set_yticks([-0.5, 0, 0.5, 1, 1.5, 2, 2.5], [vn(t, 1) for t in (-0.5, 0, 0.5, 1, 1.5, 2, 2.5)])
    ax.legend(loc="upper left", fontsize=11.5, frameon=True, framealpha=0.92, edgecolor="none", borderpad=0.3)
    save(fig, G, "gd-paths", lr=0.1, bgd=bgd, sgd=sgd, data="(1,3),(2,5),(3,7)")


@figure(G)
def gd_epochs_fig() -> None:
    """MSE after each pass over the 600 rows for batch, mini-batch and SGD, with the exact least-squares MSE."""
    ns = example("ml-fundamentals", "ml-04")
    run = ns["run_gradient_descent"]
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(600, 3))
    y = X @ np.array([3.0, -2.0, 1.5]) + 4.0 + rng.normal(0.0, 0.3, size=600)
    runs = {
        "Batch GD, 1 bước mỗi lượt": run(X, y, lr=0.1, n_epochs=15, batch_size=None),
        "Mini-batch 32, 19 bước mỗi lượt": run(X, y, lr=0.05, n_epochs=15, batch_size=32, lr_decay=0.002),
        "SGD, 600 bước mỗi lượt": run(X, y, lr=0.02, n_epochs=15, batch_size=1, lr_decay=0.002),
    }
    out = recorded_stdout("ml-fundamentals", "ml-04")
    for r in runs.values():
        assert f"MSE = {r['final_loss']:.6f}" in out
    ols = ns["compare_with_library"](X, y, n_epochs=15)["mse_ols"]
    assert f"MSE = {ols:.6f}" in out
    fig, ax = new(3.7, 3.5)
    styles = [(BLUE, "-", "o"), (ORANGE, "--", "s"), (MUTED, ":", "^")]
    for (name, r), (colour, ls, marker) in zip(runs.items(), styles):
        h = r["loss_history"]
        ax.plot(np.arange(len(h)), h, color=colour, ls=ls, lw=2, marker=marker, ms=4.5, label=name)
    ax.axhline(ols, color=INK, lw=1, ls=(0, (1, 2)))
    ax.text(3.5, ols * 1.2, f"nghiệm chính xác {vn(ols, 3)}", ha="left", va="bottom", fontsize=10.5, color=INK)
    ax.set_yscale("log")
    ax.set_yticks([0.1, 1, 10], ["0,1", "1", "10"])
    ax.minorticks_off()
    ax.set_xlabel("số lượt đọc hết dữ liệu (epoch)")
    ax.set_ylabel("MSE (thang log)")
    ax.set_xticks([0, 5, 10, 15])
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.24), fontsize=11, frameon=False)
    save(fig, G, "gd-epochs", final={k: float(v["final_loss"]) for k, v in runs.items()}, ols=float(ols),
         after_1_epoch={k: float(v["loss_history"][1]) for k, v in runs.items()})


# ---------------------------------------------------------------- ml-09 LDA and QDA

DA_X = np.array([[1.0, 2.0], [3.0, 2.0], [2.0, 1.0], [2.0, 3.0], [2.0, 2.0],
                 [4.0, 2.0], [8.0, 6.0], [4.0, 6.0], [8.0, 2.0], [6.0, 4.0]])
DA_Y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])


@figure(G)
def da_hand_fig() -> None:
    """The ten hand points: LDA's line 2x1 + x2 = 11 and QDA's circle around the tight class, with the two query points."""
    ns = example("ml-fundamentals", "ml-09")
    lda = ns["LDAScratch"]().fit(DA_X, DA_Y)
    qda = ns["QDAScratch"]().fit(DA_X, DA_Y)
    out = recorded_stdout("ml-fundamentals", "ml-09")
    wd = lda.weights_[1] - lda.weights_[0]
    bd = float(lda.biases_[1] - lda.biases_[0])
    assert np.allclose(wd, [16 / 9, 8 / 9]) and abs(bd + 88 / 9) < 1e-9
    queries = {"A": np.array([3.5, 2.5]), "B": np.array([-1.0, 2.0])}
    labels = {}
    for name, q in queries.items():
        pl, pq = lda.predict_proba(q[None])[0], qda.predict_proba(q[None])[0]
        assert f"P(y|x) = [{pl[0]:.6f}, {pl[1]:.6f}]" in out and f"P(y|x) = [{pq[0]:.6f}, {pq[1]:.6f}]" in out
        labels[name] = (pl, pq)
    g1, g2 = np.meshgrid(np.linspace(-2.5, 9.5, 500), np.linspace(-1.5, 8.0, 500))
    grid = np.column_stack([g1.ravel(), g2.ravel()])
    pq_grid = qda.predict_proba(grid)[:, 1].reshape(g1.shape)
    fig, ax = new(4.0, 3.4)
    ax.contourf(g1, g2, pq_grid, levels=[0.5, 1.01], colors=[ORANGE_TINT], alpha=0.55)
    ax.contour(g1, g2, pq_grid, levels=[0.5], colors=[ORANGE], linewidths=1.8, linestyles="--")
    xs = np.linspace(-2.5, 9.5, 2)
    ax.plot(xs, 11 - 2 * xs, color=INK, lw=1.8)
    for k, colour, marker, name in ((0, BLUE, "o", "lớp 0"), (1, ORANGE, "s", "lớp 1")):
        m = DA_Y == k
        ax.scatter(DA_X[m, 0], DA_X[m, 1], s=46, color=colour, marker=marker, zorder=4, label=name)
    for name, q in queries.items():
        ax.scatter(*q, s=70, marker="X", color=INK, zorder=5)
    ax.annotate("A", xy=queries["A"], xytext=(2.95, 2.75), fontsize=12, fontweight="bold")
    ax.annotate("B", xy=queries["B"], xytext=(-1.25, 2.4), fontsize=12, fontweight="bold")
    ax.text(2.9, 7.2, "LDA: 2x₁ + x₂ = 11", fontsize=10.5, color=INK)
    ax.text(-2.2, 6.9, "QDA: ngoài vòng\nlà lớp 1", fontsize=10.5, color=ORANGE)
    ax.set_xlim(-2.5, 9.5)
    ax.set_ylim(-1.5, 8.0)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=10.5, frameon=True, framealpha=0.92, edgecolor="none")
    save(fig, G, "da-hand", lda_line="2x1 + x2 = 11", sigma0=0.5, sigma1=4.0, pooled=2.25,
         A={"lda_p0": float(labels["A"][0][0]), "qda_p0": float(labels["A"][1][0])},
         B={"lda_p0": float(labels["B"][0][0]), "qda_p0": float(labels["B"][1][0])})


@figure(G)
def da_regions_fig() -> None:
    """Scenario 2 of the example: a tight class inside a wide tilted one. LDA draws a line, QDA a closed curve."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    rng = np.random.default_rng(42)
    cov_shared = np.array([[1.4, 0.7], [0.7, 1.1]])
    for m in ([-2.2, -1.0], [0.5, 2.0], [2.6, -0.8]):
        rng.multivariate_normal(m, cov_shared, size=90)
    X = np.vstack([rng.multivariate_normal([0.0, 0.0], [[0.45, 0.0], [0.0, 0.45]], size=200),
                   rng.multivariate_normal([0.8, 0.6], [[4.5, -2.6], [-2.6, 2.4]], size=200)])
    y = np.repeat([0, 1], 200)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    out = recorded_stdout("ml-fundamentals", "ml-09")
    models = {"lda": LinearDiscriminantAnalysis().fit(X_tr, y_tr), "qda": QuadraticDiscriminantAnalysis().fit(X_tr, y_tr)}
    accs = {k: float(accuracy_score(y_te, m.predict(X_te))) for k, m in models.items()}
    assert f"LDA: {accs['lda']:.4f} | QDA: {accs['qda']:.4f}" in out
    g1, g2 = np.meshgrid(np.linspace(-5.5, 6.5, 400), np.linspace(-4.5, 5.0, 400))
    grid = np.column_stack([g1.ravel(), g2.ravel()])
    for key, m in models.items():
        p = m.predict_proba(grid)[:, 1].reshape(g1.shape)
        fig, ax = new(3.2, 2.9)
        ax.contourf(g1, g2, p, levels=[0.5, 1.01], colors=[ORANGE_TINT], alpha=0.6)
        ax.contour(g1, g2, p, levels=[0.5], colors=[INK], linewidths=1.5)
        for k, colour, marker, name in ((0, BLUE, "o", "lớp 0"), (1, ORANGE, "s", "lớp 1")):
            mk = y_te == k
            ax.scatter(X_te[mk, 0], X_te[mk, 1], s=13, color=colour, marker=marker, alpha=0.85, lw=0, label=name)
        ax.set_xlim(-5.5, 6.5)
        ax.set_ylim(-4.5, 5.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{key.upper()}: đúng {pct(accs[key])}", loc="left", fontsize=12)
        if key == "lda":
            ax.legend(loc="lower left", fontsize=10, frameon=True, framealpha=0.9, edgecolor="none", markerscale=1.6)
        save(fig, G, f"da-regions-{key}", test_acc=accs[key], test_points=len(y_te))


# ---------------------------------------------------------------- ml-12 AdaBoost

ADA_X = np.array([[1.0, 3.0], [2.0, 4.0], [4.0, 2.0], [1.0, 1.0], [3.0, 4.0], [3.0, 1.0]])
ADA_Y = np.array([1, 1, 1, -1, -1, -1])


def _ada_panel(ax, regions, weights, wrong) -> None:
    g1, g2 = np.meshgrid(np.linspace(0, 6.7, 300), np.linspace(0, 5, 300))
    ax.contourf(g1, g2, regions(np.column_stack([g1.ravel(), g2.ravel()])).reshape(g1.shape),
                levels=[-2, 0, 2], colors=[ORANGE_TINT, BLUE_TINT], alpha=0.75)
    for lab, colour, marker, name in ((1, BLUE, "o", "nhãn +1"), (-1, ORANGE, "s", "nhãn −1")):
        m = ADA_Y == lab
        ax.scatter(ADA_X[m, 0], ADA_X[m, 1], s=900 * weights[m] + 30, color=colour, marker=marker, zorder=4,
                   edgecolors="white", linewidths=0.8, label=name)
    if wrong is not None and wrong.any():
        ax.scatter(ADA_X[wrong, 0], ADA_X[wrong, 1], s=900 * weights[wrong] + 260, facecolors="none",
                   edgecolors=INK, linewidths=1.6, zorder=5)
    ax.set_xlim(0, 6.7)
    ax.set_ylim(0, 5)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_yticks([1, 2, 3, 4])
    ax.tick_params(labelsize=14)
    ax.set_aspect("equal")


@figure(G)
def ada_rounds_fig() -> None:
    """Three rounds of the six-point hand example: the stump each round picks, the weights it sees, and the final vote."""
    ns = example("ml-fundamentals", "ml-12")
    ada = ns["AdaBoostBinaryScratch"](n_estimators=3, learning_rate=1.0).fit(ADA_X, ADA_Y)
    out = recorded_stdout("ml-fundamentals", "ml-12")
    for m, stump in enumerate(ada.estimators_):
        line = f"x_{stump.feature_idx + 1} <= {stump.threshold:.1f} -> {stump.polarity:+d} | eps = {ada.estimator_errors_[m]:.4f}"
        assert line in out, line
    assert f"F(x) trên 6 mẫu (SAMME): {np.round(ada.decision_function(ADA_X), 4).tolist()}" in out
    for m, stump in enumerate(ada.estimators_):
        w = ada.weight_history_[m]
        wrong = stump.predict(ADA_X) != ADA_Y
        fig, ax = new(3.1, 2.75)
        _ada_panel(ax, stump.predict, w, wrong)
        if stump.feature_idx == 0:
            ax.axvline(stump.threshold, color=INK, lw=1.6)
        else:
            ax.axhline(stump.threshold, color=INK, lw=1.6)
        save(fig, G, f"ada-round-{m + 1}", rule=f"x{stump.feature_idx + 1} <= {stump.threshold} -> {stump.polarity:+d}",
             weights=[round(float(v), 4) for v in w], eps=float(ada.estimator_errors_[m]), alpha=float(ada.estimator_weights_[m]))
    fig, ax = new(3.1, 2.75)
    _ada_panel(ax, lambda P: np.sign(ada.decision_function(P) + 1e-12), np.full(6, 1 / 6), None)
    leg = ax.legend(loc="upper right", fontsize=11, frameon=True, framealpha=0.95, edgecolor="none", markerscale=0.55,
                    handletextpad=0.3, borderpad=0.3, labelspacing=0.3)
    save(fig, G, "ada-round-sum", F=[round(float(v), 4) for v in ada.decision_function(ADA_X)])


@figure(G)
def ada_moons_fig() -> None:
    """One stump against 50 boosted stumps on the example's two moons, test points only."""
    from sklearn.datasets import make_moons
    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier
    X, y = make_moons(n_samples=300, noise=0.22, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    models = {
        "stump": DecisionTreeClassifier(max_depth=1, random_state=42).fit(X_tr, y_tr),
        "ada50": AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=42), n_estimators=50,
                                    learning_rate=1.0, random_state=42).fit(X_tr, y_tr),
    }
    out = recorded_stdout("ml-fundamentals", "ml-12")
    accs = {k: round(float(accuracy_score(y_te, m.predict(X_te))), 4) for k, m in models.items()}
    assert f"1 Decision Stump đơn lẻ Test Acc: {accs['stump']}" in out and f"50: {accs['ada50']}" in out
    g1, g2 = np.meshgrid(np.linspace(-1.6, 2.6, 400), np.linspace(-1.2, 1.7, 400))
    grid = np.column_stack([g1.ravel(), g2.ravel()])
    for key, m in models.items():
        p = m.predict(grid).reshape(g1.shape)
        fig, ax = new(3.2, 2.6)
        ax.contourf(g1, g2, p, levels=[-0.5, 0.5, 1.5], colors=[BLUE_TINT, ORANGE_TINT], alpha=0.8)
        for k, colour, marker, name in ((0, BLUE, "o", "lớp 0"), (1, ORANGE, "s", "lớp 1")):
            mk = y_te == k
            ax.scatter(X_te[mk, 0], X_te[mk, 1], s=16, color=colour, marker=marker, lw=0, label=name)
        ax.set_xticks([])
        ax.set_yticks([])
        if key == "stump":
            ax.legend(loc="lower left", fontsize=12, frameon=True, framealpha=0.9, edgecolor="none", markerscale=1.6)
        save(fig, G, f"ada-moons-{key}", test_acc=accs[key], test_points=len(y_te))


# ---------------------------------------------------------------- ml-17 metrics and thresholds

def _ml17_models():
    ns = example("model-evaluation", "ml-17")
    _, X_tr, X_va, X_te, y_tr, y_va, y_te = ns["prepare_churn_splits"]()
    _, fitted, val_probs = ns["evaluate_churn_models"](X_tr, y_tr, X_va, y_va)
    model = fitted["LogisticRegression"]
    return ns, model, val_probs["LogisticRegression"], y_va.to_numpy(), model.predict_proba(X_te)[:, 1], y_te.to_numpy()


@figure(G)
def eval_threshold_fig() -> None:
    """160 test customers by predicted churn probability, with the default threshold and the one chosen on validation."""
    _, _, _, _, p, y = _ml17_models()
    out = recorded_stdout("model-evaluation", "ml-17")
    counts = {}
    for tau in (0.5, 0.175):
        pred = p >= tau
        tp, fp, fn = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0))), int(np.sum(~pred & (y == 1)))
        counts[tau] = (tp, fp, fn)
        row = next(l for l in out.splitlines() if l.strip().startswith(("Mac dinh", "Toi uu Chi phi")) and f"{tau:.4f}" in l)
        assert row.split()[-7:-4] == [str(tp), str(fp), str(fn)], (row, tp, fp, fn)
    jit = np.random.default_rng(3).uniform(-0.28, 0.28, len(y))
    fig, ax = new(4.0, 2.6)
    for lab, colour, marker, name, base in ((0, BLUE, "o", "ở lại thật", 0.0), (1, ORANGE, "s", "rời đi thật", 1.0)):
        m = y == lab
        ax.scatter(p[m], base + jit[m], s=16, color=colour, marker=marker, alpha=0.75, lw=0, label=name)
    for tau, ls, txt, ha, dx in ((0.5, "-", "0,5", "left", 0.015), (0.175, "--", "0,175", "right", -0.015)):
        ax.axvline(tau, color=INK, lw=1.4, ls=ls)
        ax.text(tau + dx, 1.5, f"ngưỡng {txt}", ha=ha, va="bottom", fontsize=10.5)
    ax.set_yticks([0, 1], ["ở lại", "rời đi"])
    ax.set_ylim(-0.5, 1.85)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,5", "0,75", "1"])
    ax.set_xlabel("xác suất rời đi mô hình dự đoán")
    ax.tick_params(axis="y", length=0)
    save(fig, G, "eval-threshold", test=len(y), churned=int(y.sum()),
         at_05=dict(zip(("tp", "fp", "fn"), counts[0.5])), at_0175=dict(zip(("tp", "fp", "fn"), counts[0.175])))


@figure(G)
def eval_curves_fig() -> None:
    """ROC and precision-recall curves of the logistic model on the 160 validation customers, with the two thresholds marked."""
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    _, _, p, y, _, _ = _ml17_models()
    out = recorded_stdout("model-evaluation", "ml-17")
    auc, ap = roc_auc_score(y, p), average_precision_score(y, p)
    row = next(l for l in out.splitlines() if l.strip().startswith("LogisticRegression"))
    assert f"{auc:.4f}" in row and f"{ap:.4f}" in row
    marks = {}
    for tau in (0.5, 0.175):
        pred = p >= tau
        tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
        marks[tau] = (fp / np.sum(y == 0), tp / np.sum(y == 1), tp / max(tp + fp, 1))
    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = new(2.9, 2.9)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":", label="đoán bừa")
    ax.plot(fpr, tpr, color=BLUE, lw=2.2, label=f"mô hình, AUC {vn(auc, 2)}")
    for tau, marker in ((0.5, "o"), (0.175, "s")):
        ax.scatter([marks[tau][0]], [marks[tau][1]], s=60, color=ORANGE, marker=marker, zorder=5, edgecolors="white")
    ax.annotate("0,5", xy=marks[0.5][:2], xytext=(marks[0.5][0] + 0.08, marks[0.5][1] - 0.1), fontsize=10.5)
    ax.annotate("0,175", xy=marks[0.175][:2], xytext=(marks[0.175][0] + 0.06, marks[0.175][1] - 0.14), fontsize=10.5)
    ax.set_xlabel("tỉ lệ báo nhầm (FPR)")
    ax.set_ylabel("recall (TPR)")
    ax.set_xticks([0, 0.5, 1], ["0", "0,5", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
    ax.legend(loc="lower right", fontsize=9.5, frameon=False)
    save(fig, G, "eval-roc", roc_auc=float(auc), points={str(t): [float(v) for v in marks[t][:2]] for t in marks})
    prec, rec, _ = precision_recall_curve(y, p)
    base = float(np.mean(y))
    fig, ax = new(2.9, 2.9)
    ax.axhline(base, color=MUTED, lw=1, ls=":", label=f"đoán bừa, {vn(base, 2)}")
    ax.plot(rec, prec, color=BLUE, lw=2.2, drawstyle="steps-post", label=f"mô hình, AP {vn(ap, 2)}")
    for tau, marker in ((0.5, "o"), (0.175, "s")):
        ax.scatter([marks[tau][1]], [marks[tau][2]], s=60, color=ORANGE, marker=marker, zorder=5, edgecolors="white")
    ax.annotate("0,5", xy=(marks[0.5][1], marks[0.5][2]), xytext=(marks[0.5][1] - 0.05, marks[0.5][2] + 0.1), fontsize=10.5)
    ax.annotate("0,175", xy=(marks[0.175][1], marks[0.175][2]), xytext=(marks[0.175][1] - 0.22, marks[0.175][2] - 0.17), fontsize=10.5)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 0.5, 1], ["0", "0,5", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
    ax.legend(loc="lower left", fontsize=9.5, frameon=False)
    save(fig, G, "eval-pr", pr_auc=float(ap), base_rate=base,
         points={str(t): [float(marks[t][1]), float(marks[t][2])] for t in marks})


# ---------------------------------------------------------------- ml-18 cross-validation and leakage

@figure(G)
def cv_folds_fig() -> None:
    """Which of 20 rows each splitter holds out in each fold: shuffled KFold, GroupKFold (5 customers of 4 rows), TimeSeriesSplit."""
    from matplotlib.patches import Rectangle
    from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit
    n = 20
    groups = np.repeat(np.arange(5), 4)
    X = np.zeros((n, 1))
    schemes = [
        ("KFold xáo trộn", list(KFold(n_splits=5, shuffle=True, random_state=42).split(X))),
        ("GroupKFold: 5 khách, mỗi khách 4 dòng", list(GroupKFold(n_splits=5).split(X, groups=groups))),
        ("TimeSeriesSplit: dòng xếp theo ngày", list(TimeSeriesSplit(n_splits=5).split(X))),
    ]
    fig, axes = new(4.0, 5.6, nrows=3)
    for ax, (title, folds) in zip(axes, schemes):
        for k, (tr, va) in enumerate(folds):
            for i in range(n):
                colour = BLUE if i in tr else ORANGE if i in va else "#e4dfd6"
                ax.add_patch(Rectangle((i, len(folds) - 1 - k), 0.92, 0.85, color=colour, lw=0))
        if "Group" in title:
            for b in range(4, n, 4):
                ax.axvline(b - 0.04, color=INK, lw=1)
        ax.set_xlim(0, n)
        ax.set_ylim(-0.1, len(folds))
        ax.set_yticks([len(folds) - 1 - k + 0.42 for k in range(len(folds))], [f"lần {k + 1}" for k in range(len(folds))], fontsize=10)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, loc="left", fontsize=11.5)
    handles = [Rectangle((0, 0), 1, 1, color=BLUE), Rectangle((0, 0), 1, 1, color=ORANGE), Rectangle((0, 0), 1, 1, color="#e4dfd6")]
    axes[-1].legend(handles, ["dùng để học", "dùng để đo", "chưa dùng"], loc="upper center", bbox_to_anchor=(0.5, -0.08),
                    ncol=3, fontsize=10, frameon=False, handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(h_pad=1.2)
    save(fig, G, "cv-folds", rows=n, folds={t: [[int(i) for i in va] for _, va in f] for t, f in schemes})


@figure(G)
def cv_leak_fig() -> None:
    """Two of the example's leakage traps on data with no real signal: the leaky score against the clean one."""
    ns = example("model-evaluation", "ml-18")
    table = ns["demonstrate_five_leakage_traps"]()
    out = recorded_stdout("model-evaluation", "ml-18")
    rows = {r["trap"]: r for _, r in table.iterrows()}
    picks = [("2. SelectKBest ngoai CV", "Chọn 15 trong\n500 cột nhiễu"), ("3. Group leakage (KFold)", "Cùng một khách\nở cả hai phía")]
    for key, _ in picks:
        r = rows[key]
        line = next(l for l in out.splitlines() if key in l)
        assert f"{r['leaky']:.4f}" in line and f"{r['clean']:.4f}" in line, line
    fig, ax = new(4.0, 2.8)
    for i, (key, label) in enumerate(picks):
        r = rows[key]
        ax.bar(i - 0.19, r["leaky"] * 100, width=0.36, color=ORANGE, hatch="//", edgecolor="white", label="đo rò rỉ" if i == 0 else None)
        ax.bar(i + 0.19, r["clean"] * 100, width=0.36, color=BLUE, label="đo sạch" if i == 0 else None)
        ax.text(i - 0.19, r["leaky"] * 100 + 1.5, pct(r["leaky"], 1), ha="center", fontsize=10.5)
        ax.text(i + 0.19, r["clean"] * 100 - 3, pct(r["clean"], 1), ha="center", va="top", fontsize=10.5, color="white")
    ax.axhline(50, color=INK, lw=1, ls=":")
    ax.text(1.42, 51.5, "đoán bừa", ha="left", fontsize=10)
    ax.set_xlim(-0.5, 1.9)
    ax.set_xticks([0, 1], [p[1] for p in picks], fontsize=10.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 126)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("độ chính xác (%)")
    ax.legend(loc="upper left", fontsize=10, frameon=False, ncol=2)
    save(fig, G, "cv-leak", **{k: {"leaky": float(rows[k]["leaky"]), "clean": float(rows[k]["clean"])} for k, _ in picks})


# ---------------------------------------------------------------- ev-03 learning curves and error analysis

def _ev03_split():
    ns = example("model-evaluation", "ev-03")
    _, _, (Xh_tr, _, yh_tr, _), _ = ns["run_baseline_ladder"]()
    return ns, Xh_tr, yh_tr


@figure(G)
def ev_curves_fig() -> None:
    """Learning curves of the three regimes in ev-03 (5-fold CV on the 480 training houses), on one shared scale."""
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import learning_curve
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeRegressor
    ns, X, y = _ev03_split()
    out = recorded_stdout("model-evaluation", "ev-03")
    specs = [("bias", "HighBias: Tree(depth=2)", DecisionTreeRegressor(max_depth=2, random_state=42)),
             ("ok", "Balanced: LinearRegression", LinearRegression()),
             ("var", "HighVar: Tree(depth=None)", DecisionTreeRegressor(random_state=42))]
    for key, label, est in specs:
        pipe = Pipeline([("prep", ns["build_housing_prep"]()), ("reg", est)])
        sizes, tr, va = learning_curve(pipe, X, y, cv=5, train_sizes=np.linspace(0.2, 1.0, 5),
                                       scoring="neg_root_mean_squared_error", n_jobs=1)
        trm, vam = np.abs(-tr.mean(axis=1)), np.abs(-va.mean(axis=1))
        line = next(l for l in out.splitlines() if label in l)
        assert f"{trm[-1]:.4f}" in line and f"{vam[-1]:.4f}" in line, line
        fig, ax = new(2.7, 2.6)
        ax.plot(sizes, trm, color=BLUE, marker="o", lw=2, ms=5, label="học")
        ax.plot(sizes, vam, color=ORANGE, marker="s", ls="--", lw=2, ms=5, label="kiểm định")
        ax.fill_between(sizes, trm, vam, color=ORANGE_TINT, alpha=0.6, lw=0)
        ax.set_ylim(0, 2.6)
        ax.set_xlim(60, 400)
        ax.set_xticks([100, 200, 300, 400])
        ax.set_yticks([0, 0.5, 1, 1.5, 2, 2.5], ["0", "0,5", "1", "1,5", "2", "2,5"])
        ax.set_xlabel("số căn dùng để học")
        ax.set_ylabel("RMSE (tỷ)")
        ax.legend(loc="lower right" if key == "bias" else "upper right", fontsize=10, frameon=False)
        save(fig, G, f"ev-curve-{key}", sizes=[int(s) for s in sizes], train=[round(float(v), 4) for v in trm],
             val=[round(float(v), 4) for v in vam])


@figure(G)
def ev_errors_fig() -> None:
    """Out-of-fold absolute error of linear regression for each training house against its area."""
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import Pipeline
    ns, X, y = _ev03_split()
    pipe = Pipeline([("prep", ns["build_housing_prep"]()), ("reg", LinearRegression())])
    err = np.abs(y.to_numpy() - cross_val_predict(pipe, X, y, cv=5))
    area = X["area_m2"].to_numpy()
    out = recorded_stdout("model-evaluation", "ev-03")
    buckets = pd.cut(pd.Series(area), bins=[0, 60, 100, 150, 500])
    means = pd.Series(err).groupby(buckets, observed=False).mean().round(3)
    for interval, m in means.items():
        assert any(l.strip().startswith(str(interval)) and f"{m:.3f}" in l for l in out.splitlines()), (interval, m)
    big = area > 150
    fig, ax = new(3.5, 2.8)
    ax.scatter(area[~big], err[~big], s=12, color=BLUE, alpha=0.6, lw=0, label="nhà đến 150 m²")
    ax.scatter(area[big], err[big], s=34, color=ORANGE, marker="s", zorder=4, label=f"{int(big.sum())} nhà trên 150 m²")
    for lo, hi in ((0, 60), (60, 100), (100, 150), (150, 270)):
        m = float(err[(area > lo) & (area <= hi)].mean())
        ax.plot([max(lo, 25), hi], [m, m], color=INK, lw=1.6)
    ax.text(140, 2.25, f"trung bình {vn(float(err[big].mean()), 2)}", fontsize=12)
    ax.set_xlabel("diện tích (m²)", fontsize=12)
    ax.set_ylabel("sai số tuyệt đối (tỷ)", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.set_yticks([0, 1, 2, 3], ["0", "1", "2", "3"])
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.3), ncol=1, fontsize=11.5, frameon=False, markerscale=1.4)
    save(fig, G, "ev-errors", houses=len(err), bucket_means={str(k): float(v) for k, v in means.items()})


# ---------------------------------------------------------------- ml-22 K-Means

KM_X = np.array([1.0, 2.0, 4.0, 7.0, 9.0, 10.0])
KM_INIT = np.array([1.0, 4.0])
KM_STYLE = [(BLUE, "o"), (ORANGE, "s"), (GREEN, "^"), (MUTED, "D")]


def _km_by_recency(labels, recency):
    """Renumber clusters 0..3 by their mean recency, so colours follow the same order in both panels."""
    order = sorted(set(labels), key=lambda c: recency[labels == c].mean())
    return np.array([order.index(c) for c in labels]), order


@figure(G)
def km_scale_fig() -> None:
    """KMeans(4) on the raw RFM columns against the same model after StandardScaler, recency against basket size."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    ns = example("unsupervised", "ml-22")
    df, X = ns["load_rfm_data"]()
    out = recorded_stdout("unsupervised", "ml-22")
    raw = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42).fit_predict(X)
    sc = Pipeline([("scaler", StandardScaler()),
                   ("km", KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42))]).fit_predict(X)
    assert f"'ari_raw_vs_scaled': {adjusted_rand_score(raw, sc):.4f}" in out
    rec, basket = X["recency_days"].to_numpy(), X["avg_basket"].to_numpy()
    raw_r, _ = _km_by_recency(raw, rec)
    sc_r, _ = _km_by_recency(sc, rec)
    raw_names = []
    for g in range(4):
        m = raw_r == g
        raw_names.append(f"{int(rec[m].min())} đến {int(rec[m].max())} ngày")
    sc_names = ["mua gần, nhiều", "khách thường", "giỏ lớn", "lâu không mua"]
    # The names must fit the profiles: by recency order, the first buys most often, the third has the
    # largest baskets, the last has not bought for longest.
    freq = X["frequency"].to_numpy()
    means = lambda v: [float(v[sc_r == g].mean()) for g in range(4)]
    assert int(np.argmax(means(freq))) == 0 and int(np.argmax(means(basket))) == 2, (means(freq), means(basket))
    for key, lab, names in (("raw", raw_r, raw_names), ("scaled", sc_r, sc_names)):
        fig, ax = new(3.5, 3.5)
        for g in range(4):
            m = lab == g
            colour, marker = KM_STYLE[g]
            ax.scatter(rec[m], basket[m], s=13, color=colour, marker=marker, alpha=0.7, lw=0,
                       label=f"{names[g]} ({int(m.sum())})")
        ax.set_xlabel("số ngày từ lần mua cuối", fontsize=12)
        ax.set_ylabel("giỏ trung bình (triệu)", fontsize=12)
        ax.set_xlim(-5, 225)
        ax.set_ylim(0, float(np.ceil(basket.max())) + 0.5)
        ax.tick_params(labelsize=11)
        ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=10.5, frameon=False,
                  markerscale=1.6, columnspacing=0.8, handletextpad=0.3)
        save(fig, G, f"km-scale-{key}", counts=[int((lab == g).sum()) for g in range(4)], names=names)


@figure(G)
def km_scan_fig() -> None:
    """Inertia and silhouette for K = 2..8 on the scaled RFM columns, as two charts with one scale each."""
    ns = example("unsupervised", "ml-22")
    _, X = ns["load_rfm_data"]()
    scan = ns["scan_k_elbow_silhouette"](X, 2, 8)
    out = recorded_stdout("unsupervised", "ml-22")
    for _, r in scan.iterrows():
        assert f"{r['inertia']:.2f}" in out and f"{r['silhouette']:.4f}" in out, r
    ks = scan["K"].to_numpy()
    top = float(np.ceil(scan["inertia"].max() / 250) * 250)
    s_lo = float(np.floor(scan["silhouette"].min() * 20) / 20)
    s_hi = float(np.ceil(scan["silhouette"].max() * 20) / 20)
    for key, col, colour, marker, label, ticks in (
            ("inertia", "inertia", BLUE, "o", "inertia", [int(t) for t in np.arange(0, top + 1, 250 if top <= 1250 else 500)]),
            ("sil", "silhouette", ORANGE, "s", "silhouette", [round(t, 2) for t in np.arange(s_lo, s_hi + 0.001, 0.05)])):
        v = scan[col].to_numpy()
        fig, ax = new(3.0, 2.6)
        ax.plot(ks, v, color=colour, marker=marker, lw=2, ms=6)
        i4 = int(np.where(ks == 4)[0][0])
        ax.plot([4], [v[i4]], marker=marker, ms=13, mfc="none", mec=INK, mew=1.6)
        ax.set_xticks(ks)
        ax.set_xlabel("số cụm K", fontsize=12)
        ax.set_ylabel(label, fontsize=12)
        ax.tick_params(labelsize=11)
        ax.set_yticks(ticks, [vn(t, 2) if key == "sil" else f"{t:,}".replace(",", ".") for t in ticks])
        if key == "inertia":
            ax.set_ylim(0, top * 1.08)
        else:
            ax.set_ylim(s_lo, s_hi)
        save(fig, G, f"km-scan-{key}", k=[int(k) for k in ks], values=[float(x) for x in v])


@figure(G)
def km_hand_fig() -> None:
    """Lloyd's algorithm by hand on six numbers from centres 1 and 4, checked against sklearn KMeans."""
    from sklearn.cluster import KMeans
    centres = [KM_INIT.copy()]
    labels = []
    while True:
        lab = np.argmin(np.abs(KM_X[:, None] - centres[-1][None, :]), axis=1)
        labels.append(lab)
        new_c = np.array([KM_X[lab == j].mean() for j in range(2)])
        if np.allclose(new_c, centres[-1]):
            break
        centres.append(new_c)
    km = KMeans(n_clusters=2, init=KM_INIT.reshape(-1, 1), n_init=1).fit(KM_X.reshape(-1, 1))
    assert np.allclose(sorted(km.cluster_centers_.ravel()), [7 / 3, 26 / 3]) and abs(km.inertia_ - 84 / 9) < 1e-9
    assert np.allclose(centres[-1], [7 / 3, 26 / 3]) and len(centres) == 3
    rows = len(centres)
    fig, ax = new(3.8, 0.75 * rows + 0.6)
    for r in range(rows):
        y = rows - 1 - r
        lab = labels[r]
        ax.axhline(y, color=GRID, lw=1, zorder=0)
        for j, (colour, marker) in enumerate(KM_STYLE[:2]):
            m = lab == j
            ax.scatter(KM_X[m], np.full(m.sum(), y), s=70, color=colour, marker=marker, zorder=3)
            c = centres[r][j]
            ax.scatter([c], [y + 0.28], s=120, marker="v", color=colour, edgecolor=INK, lw=0.8, zorder=4)
            ax.text(c, y + 0.45, vn(c, 2), ha="center", va="bottom", fontsize=10.5)
        ax.text(-0.6, y, f"vòng {r + 1}", ha="right", va="center", fontsize=11)
    ax.set_xlim(-0.2, 11)
    ax.set_ylim(-0.5, rows - 0.1 + 0.3)
    ax.set_xticks(KM_X, [vn(x, 0) for x in KM_X])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(labelsize=11)
    ax.scatter([], [], s=70, color=BLUE, marker="o", label="điểm của tâm 1")
    ax.scatter([], [], s=70, color=ORANGE, marker="s", label="điểm của tâm 2")
    ax.scatter([], [], s=90, color=MUTED, marker="v", edgecolor=INK, lw=0.8, label="tâm đang dùng")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3, fontsize=10, frameon=False,
              handletextpad=0.2, columnspacing=0.7)
    save(fig, G, "km-hand", centres=[[round(float(c), 4) for c in cs] for cs in centres])


# ---------------------------------------------------------------- ml-23 density and hierarchical clustering

DB_X = np.array([1.0, 2.0, 3.0, 4.5, 8.0, 11.0, 12.0, 13.0, 17.0])
DB_STYLE = [(BLUE, "o"), (ORANGE, "s"), (GREEN, "^"), (INK, "D"), ("#8a63d2", "v"), ("#c2410c", "P")]


def _db_noise(ax, x, y, n):
    ax.scatter(x, y, s=22, color=MUTED, marker="x", lw=1.2, label=f"nhiễu ({n})", zorder=4)


@figure(G)
def db_moons_fig() -> None:
    """Two moons with six outliers: KMeans(2) against DBSCAN(eps=0.30, min_samples=5), as in ml-23."""
    from sklearn.cluster import DBSCAN, KMeans
    from sklearn.datasets import make_moons
    from sklearn.metrics import adjusted_rand_score
    from sklearn.preprocessing import StandardScaler
    X_m, y_m = make_moons(n_samples=260, noise=0.06, random_state=42)
    outliers = np.array([[-1.6, 1.4], [2.4, 1.3], [0.5, -1.3], [-1.3, -0.8], [2.2, -0.9], [0.4, 1.7]])
    X = StandardScaler().fit_transform(np.vstack([X_m, outliers]))
    out = recorded_stdout("unsupervised", "ml-23")
    km = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42).fit_predict(X)
    db = DBSCAN(eps=0.30, min_samples=5).fit_predict(X)
    for name, lab in (("KMeans (K=2)", km), ("DBSCAN (eps=0.30, min=5)", db)):
        line = next(l for l in out.splitlines() if name in l)
        assert f"{adjusted_rand_score(y_m, lab[:260]):.4f}" in line, line
    for key, lab in (("km", km), ("db", db)):
        fig, ax = new(3.3, 2.9)
        for g in sorted(set(lab) - {-1}):
            m = lab == g
            colour, marker = DB_STYLE[g]
            ax.scatter(X[m, 0], X[m, 1], s=13, color=colour, marker=marker, alpha=0.75, lw=0,
                       label=f"cụm {g + 1} ({int(m.sum())})")
        if (lab == -1).any():
            m = lab == -1
            _db_noise(ax, X[m, 0], X[m, 1], int(m.sum()))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=11, frameon=False,
                  markerscale=1.5, columnspacing=0.8, handletextpad=0.3)
        save(fig, G, f"db-moons-{key}", noise=int((lab == -1).sum()))


@figure(G)
def db_hand_fig() -> None:
    """DBSCAN by hand on nine numbers with eps = 1.5 and min_samples = 3, checked against sklearn."""
    from sklearn.cluster import DBSCAN
    eps, min_s = 1.5, 3
    counts = np.array([(np.abs(DB_X - x) <= eps).sum() for x in DB_X])
    core = counts >= min_s
    lab = DBSCAN(eps=eps, min_samples=min_s).fit(DB_X.reshape(-1, 1))
    core_sk = np.zeros(len(DB_X), bool)
    core_sk[lab.core_sample_indices_] = True
    assert (core_sk == core).all() and list(lab.labels_) == [0, 0, 0, 0, -1, 1, 1, 1, -1], lab.labels_
    assert list(np.where(core)[0]) == [1, 2, 6], core
    labels = lab.labels_
    fig, ax = new(4.7, 1.9)
    ax.axhline(0, color=GRID, lw=1.2, zorder=0)
    for i, x in enumerate(DB_X):
        if labels[i] == -1:
            ax.scatter([x], [0], s=45, color=MUTED, marker="x", lw=1.6, zorder=3)
        else:
            colour, marker = DB_STYLE[labels[i]]
            ax.scatter([x], [0], s=50, marker=marker, zorder=3,
                       color=colour if core[i] else "white", edgecolor=colour, lw=1.6)
        ax.text(x, 0.17, f"{counts[i]}", ha="center", va="bottom", fontsize=10.5, color=INK, fontweight="bold")
    for x, row in ((2.0, 0.62), (4.5, 0.95), (8.0, 0.62)):
        ax.plot([x - eps, x + eps], [row, row], color=INK, lw=1.2)
        for end in (x - eps, x + eps):
            ax.plot([end, end], [row - 0.07, row + 0.07], color=INK, lw=1.2)
        ax.plot([x], [row], marker="|", color=INK, ms=8)
    ax.set_xlim(0.3, 17.7)
    ax.set_ylim(-0.3, 1.25)
    ax.set_xticks(DB_X, [vn(x, 1) for x in DB_X], fontsize=9.5)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.scatter([], [], s=50, color=BLUE, marker="o", label="lõi")
    ax.scatter([], [], s=50, color="white", edgecolor=BLUE, lw=1.6, marker="o", label="biên")
    ax.scatter([], [], s=45, color=MUTED, marker="x", lw=1.6, label="nhiễu")
    ax.legend(loc="upper right", bbox_to_anchor=(1.02, 1.1), ncol=3, fontsize=10, frameon=False,
              handletextpad=0.2, columnspacing=0.8)
    save(fig, G, "db-hand", counts=[int(c) for c in counts], labels=[int(v) for v in labels])


@figure(G)
def db_density_fig() -> None:
    """Three blobs of different spread: DBSCAN with eps 0.20 and 0.55, as in ml-23 section 2."""
    from sklearn.cluster import DBSCAN
    from sklearn.datasets import make_blobs
    from sklearn.preprocessing import StandardScaler
    X, _ = make_blobs(n_samples=[120, 120, 120], centers=[[-4.0, 0.0], [0.0, 0.0], [5.0, 0.5]],
                      cluster_std=[0.28, 1.20, 0.45], random_state=42)
    X = StandardScaler().fit_transform(X)
    out = recorded_stdout("unsupervised", "ml-23")
    for key, eps in (("020", 0.20), ("055", 0.55)):
        lab = DBSCAN(eps=eps, min_samples=6).fit_predict(X)
        line = next(l for l in out.splitlines() if f"DBSCAN (eps={eps:.2f}, min=6)" in l)
        assert line.split()[-3:-1] == [str(len(set(lab) - {-1})), str(int((lab == -1).sum()))], line
        fig, ax = new(3.3, 2.7)
        for g in sorted(set(lab) - {-1}):
            m = lab == g
            colour, marker = DB_STYLE[g]
            ax.scatter(X[m, 0], X[m, 1], s=11, color=colour, marker=marker, alpha=0.75, lw=0,
                       label=f"cụm {g + 1} ({int(m.sum())})")
        m = lab == -1
        _db_noise(ax, X[m, 0], X[m, 1], int(m.sum()))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=10, frameon=False,
                  markerscale=1.5, columnspacing=0.7, handletextpad=0.3)
        save(fig, G, f"db-dens-{key}", clusters=len(set(lab) - {-1}), noise=int(m.sum()))


@figure(G)
def db_dendro_fig() -> None:
    """Ward dendrogram of the 500 scaled RFM customers, last 12 merges, cut where it leaves four groups."""
    from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
    from sklearn.preprocessing import StandardScaler
    import pandas as pd
    ns = example("unsupervised", "ml-23")
    df = pd.read_csv(ns["DATA_PATH"])
    Z = linkage(StandardScaler().fit_transform(df[ns["RFM_COLS"]]), method="ward")
    out = recorded_stdout("unsupervised", "ml-23")
    heights = np.round(Z[-6:, 2], 4).tolist()
    assert str(heights) in out, heights
    cut = (Z[-4, 2] + Z[-3, 2]) / 2
    sizes = sorted(np.bincount(fcluster(Z, t=4, criterion="maxclust"))[1:].tolist(), reverse=True)
    assert len(sizes) == 4 and sum(sizes) == len(df), sizes
    fig, ax = new(3.8, 2.9)
    dendrogram(Z, truncate_mode="lastp", p=12, ax=ax, color_threshold=0, above_threshold_color=BLUE,
               leaf_font_size=9.5, leaf_rotation=90)
    ax.axhline(cut, color=ORANGE, ls="--", lw=1.6, label="cắt ở đây: 4 nhóm")
    ax.legend(loc="upper right", fontsize=10.5, frameon=False, handlelength=1.6)
    ax.set_ylabel("độ cao hợp nhất", fontsize=12)
    ax.tick_params(axis="y", labelsize=11)
    top = float(Z[-1, 2])
    ax.set_ylim(0, top * 1.3)
    ax.set_yticks([int(t) for t in np.arange(0, top + 1, 10 if top < 60 else 20)])
    save(fig, G, "db-dendro", heights=heights, cut=round(float(cut), 2), sizes=sizes)


# ---------------------------------------------------------------- uns-03 Gaussian mixtures

def _gmm_aniso():
    """The three tilted clusters of uns-03, rebuilt with the same generator calls."""
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(42)
    cov = np.array([[1.8, 1.55], [1.55, 1.5]])
    parts = [rng.multivariate_normal([cx, 0.0], cov, size=150) for cx in (-1.8, 0.0, 1.8)]
    y = np.repeat([0, 1, 2], 150)
    return StandardScaler().fit_transform(np.vstack(parts)), y


def _ellipse(ax, mean, cov, colour):
    from matplotlib.patches import Ellipse
    vals, vecs = np.linalg.eigh(cov)
    angle = float(np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1])))
    w, h = 2 * 2 * np.sqrt(vals[1]), 2 * 2 * np.sqrt(vals[0])
    ax.add_patch(Ellipse(mean, w, h, angle=angle, fill=False, color=colour, lw=1.8, zorder=5))


@figure(G)
def gmm_aniso_fig() -> None:
    """KMeans(3) against GaussianMixture(3, full) on three tilted clusters; uncertain points ringed."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    from sklearn.mixture import GaussianMixture
    X, y = _gmm_aniso()
    out = recorded_stdout("unsupervised", "uns-03")
    km = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42).fit_predict(X)
    gmm = GaussianMixture(n_components=3, covariance_type="full", n_init=5, random_state=42).fit(X)
    gl = gmm.predict(X)
    maxp = gmm.predict_proba(X).max(axis=1)
    unsure = maxp < 0.80
    assert f"'kmeans_ari': {adjusted_rand_score(y, km):.4f}" in out
    assert f"'gmm_full_ari': {adjusted_rand_score(y, gl):.4f}" in out
    assert f"'ambiguous_lt_0_80': {int(unsure.sum())}" in out
    from sklearn.metrics import silhouette_score
    sil = {k: round(float(silhouette_score(X, l)), 2) for k, l in (("km", km), ("gmm", gl), ("true", y))}
    assert sil == {"km": 0.37, "gmm": 0.14, "true": 0.14}, sil  # quoted in uns-03
    for key, lab in (("km", km), ("gmm", gl)):
        fig, ax = new(3.3, 3.3)
        for g in range(3):
            m = lab == g
            colour, marker = KM_STYLE[g]
            ax.scatter(X[m, 0], X[m, 1], s=10, color=colour, marker=marker, alpha=0.7, lw=0,
                       label=f"cụm {g + 1}")
            if key == "gmm":
                _ellipse(ax, gmm.means_[g], gmm.covariances_[g], colour)
        if key == "gmm":
            ax.scatter(X[unsure, 0], X[unsure, 1], s=46, facecolor="none", edgecolor=INK, lw=1.1,
                       label=f"chưa chắc ({int(unsure.sum())})", zorder=6)
        ax.set_xticks([])
        ax.set_yticks([])
        lo, hi = X.min(axis=0) - 0.15, X.max(axis=0) + 0.15
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=11, frameon=False,
                  markerscale=1.6, columnspacing=0.8, handletextpad=0.3)
        save(fig, G, f"gmm-{key}", ari=round(float(adjusted_rand_score(y, lab)), 4), silhouette=sil[key],
             silhouette_true_labels=sil["true"])


@figure(G)
def gmm_hand_fig() -> None:
    """Two equal-weight normal components N(0, 1) and N(4, 1): the responsibility of each at x = 1.5."""
    from scipy.stats import norm
    x = np.linspace(-3, 7, 400)
    p1, p2 = norm.pdf(x, 0, 1), norm.pdf(x, 4, 1)
    h1, h2 = float(norm.pdf(1.5, 0, 1)), float(norm.pdf(1.5, 4, 1))
    r1 = h1 / (h1 + h2)
    assert abs(r1 - np.exp(2) / (1 + np.exp(2))) < 1e-12 and round(r1, 3) == 0.881
    fig, ax = new(3.7, 2.5)
    ax.plot(x, p1, color=BLUE, lw=2, label="thành phần 1: trung bình 0")
    ax.plot(x, p2, color=ORANGE, lw=2, ls="--", label="thành phần 2: trung bình 4")
    ax.plot([1.5, 1.5], [0, h1], color=MUTED, lw=1, ls=":")
    ax.plot([1.5], [h1], "o", color=BLUE, ms=7)
    ax.plot([1.5], [h2], "s", color=ORANGE, ms=7)
    ax.text(1.3, h1, f"{vn(h1, 3)}", fontsize=11, va="center", ha="right")
    ax.text(1.3, h2 + 0.02, f"{vn(h2, 3)}", fontsize=11, va="bottom", ha="right")
    ax.set_xticks([-2, 0, 1.5, 2, 4, 6], ["−2", "0", "1,5", "", "4", "6"])
    ax.set_yticks([0, 0.2, 0.4], ["0", "0,2", "0,4"])
    ax.set_ylim(0, 0.62)
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("mật độ", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=1, fontsize=10, frameon=False)
    save(fig, G, "gmm-hand", h1=round(h1, 4), h2=round(h2, 4), r1=round(r1, 4))


@figure(G)
def gmm_bic_fig() -> None:
    """BIC and AIC of full-covariance GaussianMixture for K = 2..7 on the scaled RFM columns."""
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler
    import pandas as pd
    ns = example("unsupervised", "uns-03")
    df = pd.read_csv(ns["DATA_PATH"])
    X = StandardScaler().fit_transform(df[ns["RFM_COLS"]])
    out = recorded_stdout("unsupervised", "uns-03")
    ks, bic, aic = list(range(2, 8)), [], []
    for k in ks:
        g = GaussianMixture(n_components=k, covariance_type="full", n_init=5, reg_covar=1e-5, random_state=42).fit(X)
        bic.append(round(float(g.bic(X)), 2))
        aic.append(round(float(g.aic(X)), 2))
        row = next(l for l in out.splitlines() if l.split()[:2] == ["full", str(k)])
        assert row.split()[2:4] == [f"{bic[-1]:.2f}", f"{aic[-1]:.2f}"], row
        p = 15 * k - 1
        assert abs((bic[-1] - aic[-1]) - p * (np.log(500) - 2)) < 0.02, k
    fig, ax = new(3.6, 2.8)
    ax.plot(ks, bic, color=BLUE, marker="o", lw=2, ms=6, label="BIC")
    ax.plot(ks, aic, color=ORANGE, marker="s", ls="--", lw=2, ms=6, label="AIC")
    kb, ka = int(np.argmin(bic)), int(np.argmin(aic))
    ax.plot([ks[kb]], [bic[kb]], "o", ms=14, mfc="none", mec=INK, mew=1.6)
    ax.plot([ks[ka]], [aic[ka]], "s", ms=14, mfc="none", mec=INK, mew=1.6)
    ax.set_xticks(ks)
    top = 1000 * int(np.ceil(max(bic) / 1000))
    ticks = list(range(0, top + 1, 1000))
    ax.set_yticks(ticks, [f"{t:,}".replace(",", ".") for t in ticks])
    ax.set_ylim(0, top)
    ax.set_xlim(1.6, 7.5)
    ax.set_xlabel("số thành phần K", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.legend(loc="upper right", fontsize=11, frameon=False)
    save(fig, G, "gmm-bic", k=ks, bic=bic, aic=aic, best_bic_k=ks[kb], best_aic_k=ks[ka])


# ---------------------------------------------------------------- ml-24 PCA and t-SNE

PCA_P = np.array([[-3.0, -1.0], [-1.0, -3.0], [1.0, 3.0], [3.0, 1.0]])


@figure(G)
def pca_scale_fig() -> None:
    """Absolute PC1 loadings on the four RFM columns, PCA on raw columns against PCA after StandardScaler."""
    ns = example("unsupervised", "ml-24")
    r = ns["inspect_rfm_pca_scaling"]()
    out = recorded_stdout("unsupervised", "ml-24")
    assert f"EVR: {r['evr_unscaled']} | |loading PC1|: {r['pc1_loadings_unscaled']}" in out
    assert f"EVR: {r['evr_scaled']} | |loading PC1|: {r['pc1_loadings_scaled']}" in out
    names = ["số ngày từ\nlần mua cuối", "số lần\nmua", "tổng chi\ntiêu", "giỏ trung\nbình"]
    x = np.arange(4)
    fig, ax = new(3.9, 2.8)
    raw_lab = f"chưa chuẩn hóa: PC1 giữ {pct(r['evr_unscaled'][0], 0)}"
    sc_lab = f"đã chuẩn hóa: PC1 giữ {pct(r['evr_scaled'][0], 0)}"
    ax.bar(x - 0.2, r["pc1_loadings_unscaled"], 0.38, color=BLUE, label=raw_lab)
    ax.bar(x + 0.2, r["pc1_loadings_scaled"], 0.38, color=ORANGE, hatch="//", edgecolor="white", label=sc_lab)
    ax.set_xticks(x, names, fontsize=10)
    ax.set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("trọng số trong PC1", fontsize=11.5)
    ax.tick_params(axis="y", labelsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.3), fontsize=10.5, frameon=False)
    save(fig, G, "pca-scale", evr_raw=r["evr_unscaled"], evr_scaled=r["evr_scaled"])


@figure(G)
def pca_hand_fig() -> None:
    """Four centred points and the variance kept along the two diagonals, as in the ml-24 hand example."""
    d1 = np.array([1.0, 1.0]) / np.sqrt(2)
    d2 = np.array([1.0, -1.0]) / np.sqrt(2)
    s1, s2, sx = float(((PCA_P @ d1) ** 2).sum()), float(((PCA_P @ d2) ** 2).sum()), float((PCA_P[:, 0] ** 2).sum())
    assert (round(sx, 9), round(s1, 9), round(s2, 9)) == (20, 32, 8)
    from sklearn.decomposition import PCA
    p = PCA(n_components=2).fit(PCA_P)
    assert np.allclose(p.explained_variance_ratio_, [0.8, 0.2]) and np.allclose(np.abs(p.components_[0]), np.abs(d1))
    fig, ax = new(3.0, 3.0)
    t = np.array([-4.3, 4.3])
    ax.plot(t * d1[0], t * d1[1], color=BLUE, lw=2, label="hướng 1: tổng 32")
    ax.plot(t * d2[0], t * d2[1], color=ORANGE, lw=2, ls="--", label="hướng 2: tổng 8")
    for pt in PCA_P:
        proj = (pt @ d1) * d1
        ax.plot([pt[0], proj[0]], [pt[1], proj[1]], color=MUTED, lw=1, ls=":")
        ax.plot(*proj, marker="o", ms=5, color=BLUE, mfc="white", mew=1.4)
        dx, dy, ha = {(-3.0, -1.0): (-0.25, 0.35, "right"), (-1.0, -3.0): (0.3, -0.45, "left"),
                      (1.0, 3.0): (-0.3, 0.45, "right"), (3.0, 1.0): (0.3, -0.45, "left")}[tuple(pt)]
        ax.text(pt[0] + dx, pt[1] + dy, f"({vn(pt[0], 0)}; {vn(pt[1], 0)})".replace("-", "−"), fontsize=10,
                ha=ha, va="center")
    ax.scatter(PCA_P[:, 0], PCA_P[:, 1], s=55, color=INK, zorder=5)
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    ax.set_xlim(-4.6, 4.6)
    ax.set_ylim(-4.6, 4.6)
    ax.set_aspect("equal")
    ax.set_xticks([-3, 0, 3], ["−3", "0", "3"])
    ax.set_yticks([-3, 0, 3], ["−3", "0", "3"])
    ax.tick_params(labelsize=10.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=1, fontsize=10.5, frameon=False)
    save(fig, G, "pca-hand", sums={"x": sx, "diag1": s1, "diag2": s2})


@figure(G)
def pca_digits_fig() -> None:
    """Cumulative explained variance of PCA on the scaled digits training split, with the 90% and 95% cut-offs."""
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    X, y = load_digits(return_X_y=True)
    X_tr, _, _, _ = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    Xs = StandardScaler().fit_transform(X_tr)
    cum = np.cumsum(PCA(random_state=42).fit(Xs).explained_variance_ratio_)
    n90, n95 = int(np.searchsorted(cum, 0.90) + 1), int(np.searchsorted(cum, 0.95) + 1)
    out = recorded_stdout("unsupervised", "ml-24")
    assert f"Digits PCA (95% var)      {n95}" in out and f"Digits PCA (90% var)      {n90}" in out, (n90, n95)
    fig, ax = new(3.7, 2.7)
    k = np.arange(1, len(cum) + 1)
    ax.plot(k, cum, color=BLUE, lw=2)
    for n, level, colour, marker in ((n90, 0.90, ORANGE, "s"), (n95, 0.95, INK, "o")):
        ax.plot([n, n], [0, cum[n - 1]], color=colour, ls="--", lw=1.2)
        ax.plot([n], [cum[n - 1]], marker=marker, color=colour, ms=7,
                label=f"{n} thành phần: {pct(level, 0)}")
    ax.set_xlim(0, 64)
    ax.set_ylim(0, 1.02)
    ax.set_xticks([0, 16, 32, 48, 64])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("số thành phần giữ lại", fontsize=12)
    ax.set_ylabel("phương sai giữ được", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=2, fontsize=10.5, frameon=False,
              columnspacing=1.0, handletextpad=0.4)
    save(fig, G, "pca-digits", n90=n90, n95=n95)


@figure(G)
def pca_tsne_fig() -> None:
    """Three 5-D clusters with C ten times farther from A than B is: PCA keeps the gap, t-SNE (perplexity 30) does not."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    rng = np.random.default_rng(42)
    A = rng.normal(0.0, 0.7, size=(80, 5))
    B = rng.normal([5.0, 0.0, 0.0, 0.0, 0.0], 0.7, size=(80, 5))
    C = rng.normal([50.0, 0.0, 0.0, 0.0, 0.0], 0.7, size=(80, 5))
    X = np.vstack([A, B, C])
    lab = np.repeat([0, 1, 2], 80)

    def ratio(Z):
        c = [Z[lab == g].mean(axis=0) for g in range(3)]
        return float(np.linalg.norm(c[0] - c[2]) / np.linalg.norm(c[0] - c[1]))

    out = recorded_stdout("unsupervised", "ml-24")
    Zp = PCA(n_components=2, random_state=42).fit_transform(X)
    Zt = TSNE(n_components=2, perplexity=30.0, max_iter=1000, init="pca", learning_rate="auto",
              random_state=42).fit_transform(X)
    assert f"PCA 2D = {round(ratio(Zp), 3)}x" in out
    assert any(l.split()[:2] == ["30", f"{ratio(Zt):.3f}"] for l in out.splitlines()), ratio(Zt)
    names = ["A", "B", "C"]
    for key, Z in (("pca", Zp), ("tsne", Zt)):
        fig, ax = new(3.3, 2.6)
        for g in range(3):
            m = lab == g
            colour, marker = KM_STYLE[g]
            ax.scatter(Z[m, 0], Z[m, 1], s=10, color=colour, marker=marker, alpha=0.7, lw=0, label=f"nhóm {names[g]}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=11, frameon=False,
                  markerscale=1.8, columnspacing=0.8, handletextpad=0.3)
        save(fig, G, f"pca-tsne-{key}", ratio=round(ratio(Z), 3))


# ---------------------------------------------------------------- ml-25 anomaly detection

LOF_X = np.array([0.0, 1.0, 2.0, 4.5, 20.0, 24.0, 28.0, 32.0])


def _lof_simple(x, k=2):
    """Simplified LOF: density = 1 / mean distance to the k nearest neighbours, score = neighbours' mean density / own."""
    D = np.abs(x[:, None] - x[None, :])
    np.fill_diagonal(D, np.inf)
    nb = np.argsort(D, axis=1, kind="stable")[:, :k]
    dens = 1 / np.array([D[i, nb[i]].mean() for i in range(len(x))])
    return np.array([dens[nb[i]].mean() / dens[i] for i in range(len(x))])


@figure(G)
def ad_density_fig() -> None:
    """A dense and a sparse cluster with 8 local and 8 global anomalies: the top 20 of IsolationForest and of LOF."""
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(42)
    dense = rng.normal(loc=[0.0, 0.0], scale=0.30, size=(140, 2))
    sparse = rng.normal(loc=[6.0, 0.0], scale=1.15, size=(140, 2))
    local = rng.normal(loc=[0.95, 0.95], scale=0.08, size=(8, 2))
    glob = rng.uniform(low=[-4.0, -4.0], high=[10.0, 4.0], size=(8, 2))
    glob[:, 1] = np.where(glob[:, 1] >= 0, 3.6, -3.6)
    X = StandardScaler().fit_transform(np.vstack([dense, sparse, local, glob]))
    if_s = -IsolationForest(n_estimators=150, contamination="auto", random_state=42).fit(X).score_samples(X)
    lof = LocalOutlierFactor(n_neighbors=20, contamination="auto", novelty=False)
    lof.fit_predict(X)
    lof_s = -lof.negative_outlier_factor_
    out = recorded_stdout("unsupervised", "ml-25")
    is_local = np.zeros(len(X), bool)
    is_local[280:288] = True
    for key, name, s in (("if", "IsolationForest", if_s), ("lof", "LOF (k=20)", lof_s)):
        top = np.zeros(len(X), bool)
        top[np.argsort(-s)[:20]] = True
        caught = int((top & is_local).sum())
        line = next(l for l in out.splitlines() if l.strip().startswith(name))
        assert line.split()[-1] == f"{caught}/8", line
        fig, ax = new(3.4, 2.7)
        ax.scatter(X[~top, 0], X[~top, 1], s=9, color=BLUE, alpha=0.5, lw=0, label="không bị đánh dấu")
        ax.scatter(X[top & ~is_local, 0], X[top & ~is_local, 1], s=30, color=ORANGE, marker="s", lw=0,
                   label="trong 20 điểm bị nghi nhất")
        loc_col = ORANGE if caught else BLUE
        ax.scatter(X[is_local, 0], X[is_local, 1], s=34, color=loc_col, marker="s" if caught else "o",
                   edgecolor=INK, lw=0.8, zorder=6)
        cx, cy = X[is_local].mean(axis=0)
        ax.annotate(f"8 bất thường cục bộ:\n{'bắt đủ 8' if caught == 8 else f'bắt {caught}/8'}", (cx, cy),
                    xytext=(cx - 0.2, cy + 1.25), fontsize=10.5, ha="center", va="bottom",
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=1, fontsize=10.5, frameon=False,
                  markerscale=1.2, handletextpad=0.3)
        save(fig, G, f"ad-top-{key}", caught=caught)


@figure(G)
def ad_hand_fig() -> None:
    """Simplified LOF scores (k = 2) on eight numbers, with sklearn's LOF for the same points recorded alongside."""
    from sklearn.neighbors import LocalOutlierFactor
    simple = _lof_simple(LOF_X)
    assert np.allclose(simple, [1.25, 2 / 3, 1.25, 2.5, 1.5, 5 / 6, 5 / 6, 1.5])
    sk = -LocalOutlierFactor(n_neighbors=2).fit(LOF_X.reshape(-1, 1)).negative_outlier_factor_
    assert np.allclose(sk[[3, 4, 5, 6, 7]], [1.75, 1, 1, 1, 1]) and sk.argmax() == 3 == simple.argmax()
    fig, (ax1, ax2) = new(4.4, 1.6, ncols=2, sharey=True, gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.08})
    for ax, lo, hi in ((ax1, -0.5, 5.1), (ax2, 18.5, 33.5)):
        ax.axhline(0, color=GRID, lw=1.2, zorder=0)
        idx = [i for i, x in enumerate(LOF_X) if lo <= x <= hi]
        for i in idx:
            hot = i == 3
            ax.scatter([LOF_X[i]], [0], s=60 if hot else 45, color=ORANGE if hot else BLUE,
                       marker="s" if hot else "o", zorder=3)
            ax.text(LOF_X[i], 0.2, vn(simple[i], 2), ha="center", va="bottom", fontsize=10.5,
                    fontweight="bold" if hot else "normal", color=INK)
        ax.set_xlim(lo, hi)
        ax.set_xticks(LOF_X[idx], [vn(x, 1) for x in LOF_X[idx]], fontsize=10)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
    ax1.set_ylim(-0.8, 0.75)
    ax1.set_yticks([])
    ax1.text(4.5, -0.42, "A", ha="center", fontsize=11, color=ORANGE, fontweight="bold")
    ax1.text(5.1, 0, "//", ha="center", va="center", fontsize=12, color=MUTED)
    save(fig, G, "ad-hand", simple=[round(float(v), 4) for v in simple], sklearn_lof=[round(float(v), 4) for v in sk])


@figure(G)
def ad_threshold_fig() -> None:
    """IsolationForest trained on clean sensor rows: test scores, the default threshold and the one tuned on validation."""
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import f1_score
    ns = example("unsupervised", "ml-25")
    _, X_tr, X_va, X_te, y_tr, y_va, y_te = ns["load_and_split_telemetry"]()
    est = IsolationForest(n_estimators=200, contamination="auto", random_state=42).fit(
        X_tr[y_tr == 0].to_numpy(dtype=np.float64))
    va = -est.score_samples(X_va.to_numpy(dtype=np.float64))
    te = -est.score_samples(X_te.to_numpy(dtype=np.float64))
    default = -est.offset_
    tau = ns["find_best_f1_threshold"](y_va, va)
    f1_auto = f1_score(y_te, (est.predict(X_te.to_numpy(dtype=np.float64)) == -1).astype(int))
    f1_tuned = f1_score(y_te, (te >= tau).astype(int))
    out = recorded_stdout("unsupervised", "ml-25")
    line = next(l for l in out.splitlines() if l.strip().startswith("IsolationForest (clean train)"))
    assert f"{f1_auto:.4f}" in line and f"{f1_tuned:.4f}" in line, (line, f1_tuned)
    n_default = int((te >= default).sum())
    assert n_default == int(((est.predict(X_te.to_numpy(dtype=np.float64)) == -1)).sum())
    rng = np.random.default_rng(3)
    jit = rng.uniform(-0.3, 0.3, len(te))
    fig, ax = new(3.9, 2.4)
    n0 = y_te == 0
    ax.scatter(te[n0], jit[n0], s=16, color=BLUE, alpha=0.6, lw=0, label=f"bình thường ({int(n0.sum())})")
    ax.scatter(te[~n0], jit[~n0], s=40, color=ORANGE, marker="s", lw=0, label=f"bất thường ({int((~n0).sum())})")
    ax.axvline(default, color=INK, ls="--", lw=1.4)
    ax.axvline(tau, color=ORANGE, lw=1.6)
    ax.text(default - 0.006, 0.42, f"mặc định:\nbáo {n_default} điểm", ha="right", va="bottom", fontsize=10, color=INK)
    ax.text(tau + 0.006, 0.42, "ngưỡng chọn\ntrên validation", ha="left", va="bottom", fontsize=10, color=ORANGE)
    ax.set_ylim(-0.45, 0.95)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("điểm bất thường (càng phải càng lạ)", fontsize=11.5)
    ax.tick_params(labelsize=10.5)
    ax.xaxis.set_major_formatter(lambda v, _: vn(v, 2))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=10.5, frameon=False)
    save(fig, G, "ad-threshold", default=round(float(default), 4), tuned=round(float(tau), 4), flagged_default=n_default,
         f1_default=round(float(f1_auto), 4), f1_tuned=round(float(f1_tuned), 4),
         flagged_tuned=int((te >= tau).sum()), caught_tuned=int(((te >= tau) & (y_te == 1)).sum()), anomalies_test=int((y_te == 1).sum()))


# ---------------------------------------------------------------- ml-14 gradient boosting libraries

def _ml14_data():
    ns = example("ml-advanced", "ml-14")
    _, X_tr, X_va, X_te, y_tr, y_va, y_te = ns["load_and_split_churn"]()
    cats = ["contract_type", "payment_method"]
    X_tr, X_va, X_te = ns["lock_categorical_dtypes"](X_tr, X_va, X_te, cats)
    return ns, X_tr, X_va, X_te, y_tr, y_va, y_te


@figure(G)
def gbdt_curves_fig() -> None:
    """Train and validation log loss per tree for the two LightGBM settings of ml-14 section 4."""
    import lightgbm as lgb
    from sklearn.metrics import log_loss
    ns, X_tr, X_va, X_te, y_tr, y_va, y_te = _ml14_data()
    out = recorded_stdout("ml-advanced", "ml-14")
    for key, leaves, min_child, label in (("tight", 15, 15, "LGBM (leaves=15, min_child=15, ES)"),
                                          ("loose", 63, 3, "LGBM (leaves=63, min_child=3, no ES)")):
        clf = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.06, num_leaves=leaves, min_child_samples=min_child,
                                 random_state=42, n_jobs=1, verbose=-1).fit(X_tr, y_tr)
        trees = np.arange(1, 251)
        tr = np.array([log_loss(y_tr, clf.predict_proba(X_tr, num_iteration=k)[:, 1]) for k in trees])
        va = np.array([log_loss(y_va, clf.predict_proba(X_va, num_iteration=k)[:, 1]) for k in trees])
        row = next(l for l in out.splitlines() if l.strip().startswith(label))
        if key == "tight":
            # early stopping with patience 20 keeps the best validation round seen before 20 rounds without gain
            best, since = 0, 0
            for k in range(1, 251):
                if va[k - 1] < va[best - 1] if best else True:
                    best, since = k, 0
                else:
                    since += 1
                    if since == 20:
                        break
            te_ll = log_loss(y_te, clf.predict_proba(X_te, num_iteration=best)[:, 1])
            tr_ll = tr[best - 1]
        else:
            best = 250
            te_ll = log_loss(y_te, clf.predict_proba(X_te)[:, 1])
            tr_ll = tr[-1]
        assert row.split()[-3:-1] == [f"{tr_ll:.4f}", f"{te_ll:.4f}"], (row, tr_ll, te_ll, best)
        fig, ax = new(3.3, 2.6)
        ax.plot(trees, tr, color=BLUE, lw=2, label="tập học")
        ax.plot(trees, va, color=ORANGE, lw=2, ls="--", label="tập kiểm định")
        if key == "tight":
            ax.axvline(best, color=INK, lw=1.2, ls=":")
            ax.text(best + 6, 0.78, f"dừng sớm:\n{best} cây", fontsize=10.5, va="top")
        ax.set_ylim(0, 1.2)
        ax.set_xlim(0, 250)
        ax.set_xticks([0, 50, 100, 150, 200, 250])
        ax.set_yticks([0, 0.4, 0.8, 1.2], ["0", "0,4", "0,8", "1,2"])
        ax.set_xlabel("số cây", fontsize=12)
        ax.set_ylabel("log loss", fontsize=12)
        ax.tick_params(labelsize=10.5)
        if key == "loose":
            ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.1), fontsize=10.5, frameon=False)
        else:
            ax.legend(loc="upper right", fontsize=10.5, frameon=False)
        save(fig, G, f"gbdt-{key}", best=int(best), train_final=round(float(tr_ll), 4), test=round(float(te_ll), 4),
             val_at_250=round(float(va[-1]), 4))


@figure(G)
def gbdt_libs_fig() -> None:
    """Test ROC-AUC of XGBoost, LightGBM, CatBoost and HistGradientBoosting with early stopping, from ml-14 section 3."""
    ns, X_tr, X_va, X_te, y_tr, y_va, y_te = _ml14_data()
    raw = ns["load_and_split_churn"]()
    bench = ns["benchmark_four_gbdt_libraries"](raw[1], raw[2], raw[3], raw[4], raw[5], raw[6],
                                                ["contract_type", "payment_method"])
    out = recorded_stdout("ml-advanced", "ml-14")
    for _, r in bench.iterrows():
        line = next(l for l in out.splitlines() if l.strip().startswith(r["model"]))
        assert line.split()[-3:] == [f"{r['test_logloss']:.4f}", f"{r['test_roc_auc']:.4f}", f"{r['test_pr_auc']:.4f}"], line
        assert str(int(r["best_trees"])) in line.split()
    names = [m.replace(" (Native)", "").replace(" (sklearn)", "") for m in bench["model"]]
    y = np.arange(len(names))[::-1]
    fig, ax = new(3.6, 2.2)
    ax.barh(y, bench["test_roc_auc"] - 0.5, left=0.5, color=BLUE, height=0.6)
    for yi, v, t in zip(y, bench["test_roc_auc"], bench["best_trees"]):
        ax.text(v + 0.008, yi, f"{vn(v, 3)}  ({int(t)} cây)", va="center", fontsize=10.5)
    ax.set_yticks(y, names, fontsize=11)
    ax.set_xlim(0.5, 1.0)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["0,5", "0,6", "0,7", "0,8", "0,9", "1"])
    ax.set_xlabel("ROC-AUC trên tập test (0,5 là đoán bừa)", fontsize=11)
    ax.tick_params(axis="x", labelsize=10.5)
    save(fig, G, "gbdt-libs", auc=[float(v) for v in bench["test_roc_auc"]], trees=[int(t) for t in bench["best_trees"]])


# ---------------------------------------------------------------- mla-02 ensembles

def _mla02_singles():
    ns = example("ml-advanced", "mla-02")
    _, X_dev, X_te, y_dev, y_te = ns["load_churn_data"]()
    probs = {}
    for name, pipe in ns["build_base_pipelines"]():
        probs[name] = pipe.fit(X_dev, y_dev).predict_proba(X_te)[:, 1]
    return ns, X_dev, X_te, y_dev, y_te, probs


@figure(G)
def ens_compare_fig() -> None:
    """Test ROC-AUC of the three single models and four ensembles of mla-02, all recomputed and checked against stdout."""
    ns, X_dev, X_te, y_dev, y_te, probs = _mla02_singles()
    out = recorded_stdout("ml-advanced", "mla-02")
    rows = [ns["evaluate_prob_predictions"](f"Single: {n}", y_te, p) for n, p in probs.items()]
    _, soft = ns["run_voting_ensembles"](X_dev, y_dev, X_te, y_te)
    stack, _ = ns["run_stacking_oof"](X_dev, y_dev, X_te, y_te)
    blend, _ = ns["run_blending_holdout"](X_dev, y_dev, X_te, y_te)
    rows += [*soft, stack, blend]
    for r in rows:
        line = next(l for l in out.splitlines() if l.strip().startswith(r["model"]))
        assert line.split()[-5:] == [f"{r[k]:.4f}" for k in ("roc_auc", "pr_auc", "logloss", "f1", "acc")], line
    labels = {"Single: logreg": "hồi quy logistic", "Single: rf": "rừng ngẫu nhiên", "Single: lgbm": "LightGBM",
              "Voting (soft equal)": "bỏ phiếu mềm, đều", "Voting (soft [1,1,2])": "bỏ phiếu mềm, 1:1:2",
              "StackingClassifier (OOF 5-fold)": "stacking (OOF)", "Blending (75/25 holdout)": "blending (holdout)"}
    y = np.arange(len(rows))[::-1]
    fig, ax = new(3.8, 3.3)
    for yi, r in zip(y, rows):
        single = r["model"].startswith("Single")
        ax.barh(yi, r["roc_auc"] - 0.5, left=0.5, height=0.62, color=BLUE if single else ORANGE,
                hatch=None if single else "//", edgecolor="white")
        ax.text(r["roc_auc"] + 0.006, yi, vn(r["roc_auc"], 3), va="center", fontsize=12)
    ax.set_yticks(y, [labels[r["model"]] for r in rows], fontsize=12)
    ax.set_xlim(0.5, 1.0)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["0,5", "0,6", "0,7", "0,8", "0,9", "1"])
    ax.set_xlabel("ROC-AUC trên 160 khách của tập test", fontsize=12)
    ax.tick_params(axis="x", labelsize=11.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="mô hình đơn"), Patch(facecolor=ORANGE, hatch="//", edgecolor="white",
                                                                      label="kết hợp")],
              loc="upper center", bbox_to_anchor=(0.3, -0.2), ncol=2, fontsize=12, frameon=False)
    save(fig, G, "ens-compare", auc={labels[r["model"]]: r["roc_auc"] for r in rows})


@figure(G)
def ens_agree_fig() -> None:
    """Predicted churn probability of logistic regression against LightGBM for each test customer."""
    ns, X_dev, X_te, y_dev, y_te, probs = _mla02_singles()
    corr = float(np.corrcoef(probs["logreg"], probs["lgbm"])[0, 1])
    out = recorded_stdout("ml-advanced", "mla-02")
    assert f"{corr:.4f}" in next(l for l in out.splitlines() if l.startswith("logreg  1.0000")), corr
    yv = y_te.to_numpy()
    # How many of the three models are wrong on each test customer at threshold 0.5 (quoted in the lesson).
    wrong = sum(((p >= 0.5).astype(int) != yv).astype(int) for p in probs.values())
    dist = np.bincount(wrong, minlength=4).tolist()
    assert f"Accuracy = {(wrong <= 1).mean():.4f}" in out
    lgbm_ok = (probs["lgbm"] >= 0.5).astype(int) == yv
    vote_vs_lgbm = {"fixed": int(((wrong == 1) & ~lgbm_ok).sum()), "broken": int(((wrong == 2) & lgbm_ok).sum())}
    # Blending flags few customers at 0.5: replay run_blending_holdout and tie it to the recorded F1.
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42)
    zv, zt = [], []
    for _, pipe in ns["build_base_pipelines"]():
        pipe.fit(X_tr, y_tr)
        zv.append(pipe.predict_proba(X_val)[:, 1])
        zt.append(pipe.predict_proba(X_te)[:, 1])
    from sklearn.linear_model import LogisticRegression as _LR
    blend_p = _LR(max_iter=1000, C=0.2, random_state=42).fit(np.column_stack(zv), y_val).predict_proba(np.column_stack(zt))[:, 1]
    blend_f1 = f1_score(yv, (blend_p >= 0.5).astype(int))
    assert any(l.strip().startswith("Blending") and f"{blend_f1:.4f}" in l for l in out.splitlines()), blend_f1
    loose_p = _LR(max_iter=1000, C=1.0, random_state=42).fit(np.column_stack(zv), y_val).predict_proba(np.column_stack(zt))[:, 1]
    blend = {"flagged_at_0_5": int((blend_p >= 0.5).sum()), "max_prob": round(float(blend_p.max()), 3),
             "flagged_at_0_5_with_C_1": int((loose_p >= 0.5).sum()),
             "lgbm_flagged_at_0_5": int((probs["lgbm"] >= 0.5).sum()), "churners": int(yv.sum())}
    # Leaky stacking: meta-learner fitted on in-sample predictions of models refitted on all of Dev.
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss, roc_auc_score
    names, ins = [], []
    for name, pipe in ns["build_base_pipelines"]():
        names.append(name)
        ins.append(pipe.fit(X_dev, y_dev).predict_proba(X_dev)[:, 1])
    meta = LogisticRegression(max_iter=1000, C=0.2, random_state=42).fit(np.column_stack(ins), y_dev)
    leak_p = meta.predict_proba(np.column_stack([probs[n] for n in names]))[:, 1]
    leak = {"in_sample_auc": {n: round(float(roc_auc_score(y_dev, z)), 4) for n, z in zip(names, ins)},
            "coef": {n: round(float(c), 3) for n, c in zip(names, meta.coef_[0])},
            "test_auc": round(float(roc_auc_score(y_te, leak_p)), 4)}
    avg_ll = round(float(log_loss(y_te, np.mean([probs[n] for n in names], axis=0))), 4)
    mean_ll = round(float(np.mean([log_loss(y_te, probs[n]) for n in names])), 4)
    fig, ax = new(3.2, 3.45)
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.2, zorder=0)
    ax.scatter(probs["logreg"][yv == 0], probs["lgbm"][yv == 0], s=16, color=BLUE, alpha=0.65, lw=0,
               label=f"ở lại ({int((yv == 0).sum())})")
    ax.scatter(probs["logreg"][yv == 1], probs["lgbm"][yv == 1], s=24, color=ORANGE, marker="s", alpha=0.8, lw=0,
               label=f"rời đi ({int((yv == 1).sum())})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ticks = [0, 0.5, 1]
    ax.set_xticks(ticks, ["0", "0,5", "1"])
    ax.set_yticks(ticks, ["0", "0,5", "1"])
    ax.set_xlabel("xác suất theo hồi quy logistic", fontsize=11)
    ax.set_ylabel("xác suất theo LightGBM", fontsize=11)
    ax.tick_params(labelsize=10.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=10.5, frameon=False,
              handletextpad=0.2, columnspacing=1.0)
    save(fig, G, "ens-agree", corr=round(corr, 4), wrong_models_count=dist, vote_vs_lgbm=vote_vs_lgbm,
         blending=blend, leaky_stacking=leak,
         logloss_of_average=avg_ll, mean_single_logloss=mean_ll,
         test_prob_max={n: round(float(probs[n].max()), 3) for n in names})


# ---------------------------------------------------------------- ml-19 Optuna

_ML19_CACHE: dict = {}


def _ml19_study():
    """Replay the seeded Optuna study of ml-19 and score each finished trial on test (illustration only)."""
    if _ML19_CACHE:
        return _ML19_CACHE
    import optuna
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ns = example("ml-advanced", "ml-19")
    _, X_dev, X_te, y_dev, y_te = ns["load_and_split_churn"]()
    study = ns["run_optuna_study"](X_dev, y_dev, n_trials=30)
    done = optuna.trial.TrialState.COMPLETE
    trials = []
    for t in study.trials:
        row = {"n": t.number, "done": t.state == done, "iv": dict(t.intermediate_values)}
        if row["done"]:
            pipe = ns["build_lgbm_pipeline"](**t.params, subsample_freq=1).fit(X_dev, y_dev)
            row["cv"] = float(t.value)
            row["p"] = pipe.predict_proba(X_te)[:, 1]
            row["test"] = float(roc_auc_score(y_te, row["p"]))
            row["lr"] = float(t.params["learning_rate"])
        trials.append(row)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base = ns["build_lgbm_pipeline"](n_estimators=100, learning_rate=0.08, num_leaves=31)
    base_folds = cross_val_score(base, X_dev, y_dev, cv=cv, scoring="roc_auc")
    base_p = base.fit(X_dev, y_dev).predict_proba(X_te)[:, 1]
    base_test = float(roc_auc_score(y_te, base_p))
    best_folds = cross_val_score(ns["build_lgbm_pipeline"](**study.best_params, subsample_freq=1), X_dev, y_dev,
                                 cv=cv, scoring="roc_auc")
    out = recorded_stdout("ml-advanced", "ml-19")
    n_done = sum(r["done"] for r in trials)
    assert f"hoàn thành={n_done}, bị cắt tỉa (Pruned)={len(trials) - n_done}" in out
    assert f"Baseline LGBM      {base_folds.mean():.4f}        {base_test:.4f}" in out
    best = next(r for r in trials if r["n"] == study.best_trial.number)
    assert f"Optuna TPE + Pruner (30)      {best['cv']:.4f}        {best['test']:.4f}" in out
    assert abs(best_folds.mean() - best["cv"]) < 1e-12
    # Pruning decisions, replayed with Optuna's rule: best running mean so far against the median of finished trials.
    prunes = []
    for r in trials:
        if r["done"]:
            continue
        step = max(r["iv"])
        before = [s for s in trials if s["done"] and s["n"] < r["n"]]
        med = float(np.median([s["iv"][step] for s in before]))
        own = max(r["iv"].values())
        assert own < med
        prunes.append({"trial": r["n"], "fold": step + 1, "own": round(own, 4), "median": round(med, 4),
                       "finished_before": len(before)})
    # Paired bootstrap of the test ROC-AUC gap (hand-set minus Optuna's choice) over the 160 test customers.
    rng = np.random.default_rng(0)
    yv = y_te.to_numpy()
    gaps = []
    while len(gaps) < 2000:
        idx = rng.integers(0, len(yv), len(yv))
        if yv[idx].min() == yv[idx].max():
            continue
        gaps.append(roc_auc_score(yv[idx], base_p[idx]) - roc_auc_score(yv[idx], best["p"][idx]))
    boot = {"gap": round(base_test - best["test"], 4), "ci95": [round(float(q), 3) for q in np.percentile(gaps, [2.5, 97.5])],
            "resamples": 2000, "seed": 0}
    _ML19_CACHE.update(ns=ns, trials=trials, best=best, base_cv=float(base_folds.mean()), base_test=base_test, boot=boot,
                       base_folds=base_folds, best_folds=best_folds, prunes=prunes)
    return _ML19_CACHE


@figure(G)
def opt_history_fig() -> None:
    """CV ROC-AUC of each Optuna trial with the running best, pruned trials and the hand-set LightGBM."""
    d = _ml19_study()
    trials = d["trials"]
    done = [r for r in trials if r["done"]]
    fig, ax = new(3.6, 3.0)
    ax.axvspan(-0.5, 9.5, color=GRID, alpha=0.35, lw=0)
    ax.text(4.5, 0.8245, "10 lượt đầu\nngẫu nhiên", ha="center", va="center", fontsize=9.5, color=MUTED, linespacing=1.1)
    ax.axhline(d["base_cv"], color=MUTED, lw=1.2, ls="--", label=f"đặt tay ({vn(d['base_cv'], 3)})")
    ax.scatter([r["n"] for r in done], [r["cv"] for r in done], s=26, color=BLUE, zorder=3, label="lượt chạy đủ 5 fold")
    pr = [r["n"] for r in trials if not r["done"]]
    ax.scatter(pr, [0.762] * len(pr), s=30, marker="s", color=ORANGE, zorder=3, label="bị cắt sớm")
    xs, best, run = [], [], -1.0
    for r in trials:
        if r["done"]:
            run = max(run, r["cv"])
        if run > 0:
            xs.append(r["n"])
            best.append(run)
    ax.step(xs, best, where="post", color=GREEN, lw=2, label=f"tốt nhất tới lúc đó ({vn(d['best']['cv'], 3)})")
    ax.set_xlim(-0.5, 29.5)
    ax.set_ylim(0.755, 0.835)
    ax.set_xticks([0, 10, 20, 29])
    ax.set_yticks([0.76, 0.78, 0.80, 0.82], ["0,76", "0,78", "0,80", "0,82"])
    ax.set_xlabel("lượt thử (trial)", fontsize=11)
    ax.set_ylabel("ROC-AUC kiểm định chéo", fontsize=11)
    ax.tick_params(labelsize=10.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=9.5, frameon=False,
              columnspacing=0.8, handletextpad=0.3)
    save(fig, G, "opt-history", best_trial=d["best"]["n"], best_cv=round(d["best"]["cv"], 4),
         base_cv=round(d["base_cv"], 4), pruned=d["prunes"])


@figure(G)
def opt_cvtest_fig() -> None:
    """CV against test ROC-AUC for every finished trial; test is scored for illustration, never for choosing."""
    d = _ml19_study()
    done = [r for r in d["trials"] if r["done"]]
    cvs = np.array([r["cv"] for r in done])
    tests = np.array([r["test"] for r in done])
    corr = float(np.corrcoef(cvs, tests)[0, 1])
    top = done[int(tests.argmax())]
    fig, ax = new(3.4, 3.2)
    ax.scatter(cvs, tests, s=26, color=BLUE, zorder=3, label=f"{len(done)} lượt Optuna")
    ax.scatter([d["base_cv"]], [d["base_test"]], s=46, marker="s", color=ORANGE, zorder=4, label="đặt tay")
    b = d["best"]
    ax.scatter([b["cv"]], [b["test"]], s=170, facecolors="none", edgecolors=INK, lw=1.4, zorder=4)
    ax.annotate("Optuna chọn", (b["cv"], b["test"] + 0.003), xytext=(b["cv"] + 0.002, b["test"] + 0.019), fontsize=10,
                ha="center", va="bottom", arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.annotate(f"lượt {top['n']}", (top["cv"], top["test"]), xytext=(top["cv"] - 0.008, top["test"] - 0.009),
                fontsize=10, ha="right", va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    xs_all = np.append(cvs, d["base_cv"])
    ys_all = np.append(tests, d["base_test"])
    ax.set_xlim(float(xs_all.min()) - 0.01, float(xs_all.max()) + 0.013)
    ax.set_ylim(float(ys_all.min()) - 0.01, float(ys_all.max()) + 0.03)
    ax.set_xlabel("ROC-AUC kiểm định chéo", fontsize=11)
    ax.set_ylabel("ROC-AUC trên tập test", fontsize=11)
    ax.tick_params(labelsize=10.5)
    ax.legend(loc="upper left", fontsize=10, frameon=False, handletextpad=0.3)
    save(fig, G, "opt-cvtest", corr=round(corr, 3), top_test_trial=top["n"], top_test=round(top["test"], 4),
         top_test_cv=round(top["cv"], 4), chosen_test=round(b["test"], 4), base_test=round(d["base_test"], 4),
         base_folds=[round(float(v), 3) for v in d["base_folds"]], best_folds=[round(float(v), 3) for v in d["best_folds"]],
         test_minus_cv={"min": round(float((tests - cvs).min()), 3), "max": round(float((tests - cvs).max()), 3),
                        "hand_set": round(d["base_test"] - d["base_cv"], 3)},
         top10_cv_learning_rate_max=round(max(r["lr"] for r in sorted(done, key=lambda r: -r["cv"])[:10]), 4),
         bootstrap_test_gap=d["boot"])


# ---------------------------------------------------------------- mla-04 importance, SHAP, calibration

MLA04_NUM = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
MLA04_CAT = ["contract_type", "payment_method"]
MLA04_NAMES = {"contract_type": "loại hợp đồng", "tenure_months": "số tháng đã dùng",
               "support_tickets": "số lần gọi hỗ trợ", "usage_gb": "dung lượng dùng", "payment_method": "cách thanh toán",
               "monthly_fee": "phí tháng", "is_vip": "khách VIP", "random_noise": "cột nhiễu ngẫu nhiên"}


def _mla04_data():
    ns = example("ml-advanced", "mla-04")
    return (ns, *ns["load_and_split_three_way"]())


def _mla04_rows(out: str, header: str, n: int) -> list[list[str]]:
    lines = out.splitlines()
    i = next(k for k, l in enumerate(lines) if l.split() == header.split())
    return [l.split() for l in lines[i + 1:i + 1 + n]]


@figure(G)
def imp_fig() -> None:
    """Tree importance (share of total gain) against permutation importance with a pure-noise column."""
    ns, df, X_tr, X_val, X_te, y_tr, y_val, y_te = _mla04_data()
    out = recorded_stdout("ml-advanced", "mla-04")
    imp = ns["compare_mdi_vs_permutation"](X_tr, y_tr, X_val, y_val)
    rec = _mla04_rows(out, "feature  mdi_gain_share  perm_auc_drop  perm_std", len(imp))
    for r, (_, row) in zip(rec, imp.iterrows()):
        assert r == [row["feature"], f"{row['mdi_gain_share']:.4f}", f"{row['perm_auc_drop']:.4f}",
                     f"{row['perm_std']:.4f}"], r
    # Refit the same noisy model to read the booster's other importance types.
    rng = np.random.default_rng(42)
    X_n = X_tr.copy()
    X_n["random_noise"] = rng.normal(0.0, 1.0, size=len(X_n))
    pipe = ns["build_xgb_pipeline"](MLA04_NUM + ["random_noise"], MLA04_CAT).fit(X_n, y_tr)
    booster = pipe.named_steps["clf"].get_booster()
    shares = {}
    for kind in ("gain", "total_gain", "weight"):
        sc = booster.get_score(importance_type=kind)
        tot = sum(sc.values())
        agg = {c: 0.0 for c in X_n.columns}
        for f, v in sc.items():
            agg[next(c for c in X_n.columns if f == c or f.startswith(c + "_"))] += v / tot
        shares[kind] = agg
    assert all(abs(shares["gain"][r["feature"]] - r["mdi_gain_share"]) < 6e-5 for _, r in imp.iterrows())
    feats = list(imp["feature"])
    y = np.arange(len(feats))[::-1]
    labels = [MLA04_NAMES[f] for f in feats]
    colors = [ORANGE if f == "random_noise" else BLUE for f in feats]

    fig, ax = new(3.5, 3.4)
    vals = [shares["total_gain"][f] for f in feats]
    ax.barh(y, vals, color=colors, height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v + 0.004, yi, pct(v), va="center", fontsize=11.5)
    ax.set_yticks(y, labels, fontsize=12)
    ax.set_xlim(0, 0.25)
    ax.set_xticks([0, 0.1, 0.2], ["0", "10%", "20%"])
    ax.set_xlabel("phần trong tổng gain của cây", fontsize=12)
    ax.tick_params(axis="x", labelsize=11.5)
    save(fig, G, "imp-tree", total_gain_share={f: round(shares["total_gain"][f], 3) for f in feats},
         split_count_share={f: round(shares["weight"][f], 3) for f in feats},
         avg_gain_share={f: round(shares["gain"][f], 3) for f in feats})

    fig, ax = new(3.5, 3.4)
    m, s = imp["perm_auc_drop"].to_numpy(), imp["perm_std"].to_numpy()
    ax.barh(y, m, xerr=s, color=colors, height=0.62, error_kw=dict(ecolor=INK, lw=1, capsize=2.5))
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, labels, fontsize=12)
    ax.set_xlim(-0.03, 0.14)
    ax.set_xticks([0, 0.05, 0.1], ["0", "0,05", "0,1"])
    ax.set_xlabel("ROC-AUC giảm khi xáo trộn cột", fontsize=12)
    ax.tick_params(axis="x", labelsize=11.5)
    save(fig, G, "imp-perm", perm_auc_drop=dict(zip(feats, [float(v) for v in m])),
         perm_std=dict(zip(feats, [float(v) for v in s])))


@figure(G)
def shap_local_fig() -> None:
    """SHAP waterfall, on the logit scale, of the test customer with the highest predicted churn."""
    import shap
    ns, df, X_tr, X_val, X_te, y_tr, y_val, y_te = _mla04_data()
    out = recorded_stdout("ml-advanced", "mla-04")
    pipe = ns["build_xgb_pipeline"](MLA04_NUM, MLA04_CAT, max_depth=4, learning_rate=0.06, n_estimators=140).fit(X_tr, y_tr)
    _, loc = ns["explain_with_shap"](pipe, X_te)
    assert (f"Test #{loc['sample_pos']}: base_logit={loc['base_value_logit']}, final_logit={loc['final_logit']}, "
            f"P(churn)={loc['pred_prob']}") in out
    X_enc = pipe.named_steps["prep"].transform(X_te)
    vals = shap.TreeExplainer(pipe.named_steps["clf"])(X_enc).values[loc["sample_pos"]]
    top = loc["top_contribs"]
    rest = float(vals.sum() - top["shap_value"].sum())
    row = X_te.iloc[loc["sample_pos"]]
    contract_vn = {"Month-to-month": "theo tháng", "One year": "1 năm", "Two year": "2 năm"}

    def nice(feat: str) -> str:
        """Describe the feature as this customer has it, e.g. 'gọi hỗ trợ 4 lần'."""
        if feat.startswith("contract_type_"):
            kind = feat.removeprefix("contract_type_")
            return f"hợp đồng {contract_vn[kind]}" if row["contract_type"] == kind else f"không phải\nhợp đồng {contract_vn[kind]}"
        if feat.startswith("payment_method_"):
            kind = feat.removeprefix("payment_method_")
            return f"trả bằng {kind}" if row["payment_method"] == kind else f"không trả\nbằng {kind}"
        v = row[feat]
        if feat == "usage_gb" and v != v:  # NaN
            return "thiếu số GB"
        return {"support_tickets": lambda: f"gọi hỗ trợ {int(v)} lần", "monthly_fee": lambda: f"phí tháng {vn(v, 1)}",
                "usage_gb": lambda: f"dùng {vn(v, 0)} GB", "tenure_months": lambda: f"đã dùng {int(v)} tháng",
                "is_vip": lambda: "khách VIP" if v else "không phải VIP"}[feat]()

    steps = [(nice(f), float(v)) for f, v in zip(top["feature"], top["shap_value"])]
    steps.append((f"{len(vals) - len(top)} cột còn lại", rest))
    base = loc["base_value_logit"]
    fig, ax = new(3.7, 4.3)
    cur = base
    n = len(steps)
    ys = np.arange(n + 2)[::-1]
    ax.plot([base, base], [ys[0] - 0.35, ys[0] + 0.35], color=INK, lw=2.5)
    f2 = lambda v: f"{v:.2f}".replace(".", ",").replace("-", "−")
    ax.text(base + 0.08, ys[0], f2(base), ha="left", va="center", fontsize=12.5)
    for (lab, v), yi in zip(steps, ys[1:-1]):
        ax.barh(yi, v, left=cur, height=0.6, color=ORANGE if v > 0 else BLUE)
        ax.text(cur + v + 0.06, yi, f"+{f2(v)}" if v > 0 else f2(v), va="center", fontsize=12.5)
        ax.plot([cur + v, cur + v], [yi - 0.3, yi - 0.7], color=MUTED, lw=0.8)
        cur += v
    assert abs(cur - loc["final_logit"]) < 1e-3
    ax.plot([cur, cur], [ys[-1] - 0.35, ys[-1] + 0.35], color=INK, lw=2.5)
    ax.text(cur - 0.08, ys[-1], f"{f2(cur)}, tức P = {vn(loc['pred_prob'], 3)}", ha="right", va="center", fontsize=12.5)
    ax.axvline(0, color=GRID, lw=1, ls="--", zorder=0)
    ax.set_yticks(ys, ["giá trị nền"] + [s[0] for s in steps] + ["dự đoán"], fontsize=12.5)
    path_pts = np.cumsum([base] + [v for _, v in steps])
    lo, hi = float(min(path_pts.min(), 0)), float(max(path_pts.max(), 0))
    ax.set_xlim(lo - 0.9, hi + 0.9)
    ax.set_xticks(list(range(int(np.floor(lo)), int(np.ceil(hi)) + 1)))
    ax.set_xlabel("log-odds rời mạng\n(0 tương ứng P = 0,5)", fontsize=12.5)
    ax.tick_params(axis="x", labelsize=12)
    save(fig, G, "shap-local", base=base, final=loc["final_logit"], prob=loc["pred_prob"],
         contributions={s[0].replace("\n", " "): round(s[1], 4) for s in steps}, train_churn_rate=round(float(y_tr.mean()), 4))


@figure(G)
def cal_curve_fig() -> None:
    """Reliability curve on test (5 groups of 32 by predicted probability), raw XGBoost against Platt scaling."""
    from sklearn.calibration import CalibratedClassifierCV, calibration_curve
    from sklearn.frozen import FrozenEstimator
    from sklearn.metrics import brier_score_loss, log_loss
    ns, df, X_tr, X_val, X_te, y_tr, y_val, y_te = _mla04_data()
    out = recorded_stdout("ml-advanced", "mla-04")
    raw = ns["build_xgb_pipeline"](MLA04_NUM, MLA04_CAT, max_depth=6, learning_rate=0.15, n_estimators=220).fit(X_tr, y_tr)
    sig = CalibratedClassifierCV(FrozenEstimator(raw), method="sigmoid").fit(X_val, y_val)
    iso = CalibratedClassifierCV(FrozenEstimator(raw), method="isotonic").fit(X_val, y_val)
    yv = y_te.to_numpy()
    probs = {k: e.predict_proba(X_te)[:, 1] for k, e in (("raw", raw), ("sig", sig), ("iso", iso))}
    rec = {r[-5]: r[-4:] for r in _mla04_rows(out, "model  brier_score  log_loss  roc_auc  mean_pred_prob", 3)}
    for key, name in (("raw", "XGB"), ("sig", "(Platt)"), ("iso", "Regression")):
        p = probs[key]
        assert rec[name][0] == f"{brier_score_loss(yv, p):.4f}" and rec[name][3] == f"{p.mean():.4f}", (key, rec[name])
    curves = {k: calibration_curve(yv, probs[k], n_bins=5, strategy="quantile") for k in ("raw", "sig")}
    fig, ax = new(3.3, 3.3)
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.2, zorder=0)
    t, m = curves["raw"]
    ax.plot(m, t, color=BLUE, marker="o", ms=6, lw=1.6, label="XGBoost gốc")
    t2, m2 = curves["sig"]
    ax.plot(m2, t2, color=ORANGE, marker="s", ms=6, lw=1.6, label="sau Platt")
    ax.annotate(f"dự đoán {vn(m[2], 2)}\nthật {vn(t[2], 2)}", (m[2], t[2]), xytext=(0.2, 0.5), fontsize=10,
                ha="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 0.8)
    ax.set_aspect("equal")
    ticks = [0, 0.2, 0.4, 0.6, 0.8]
    ax.set_xticks(ticks, ["0", "0,2", "0,4", "0,6", "0,8"])
    ax.set_yticks(ticks, ["0", "0,2", "0,4", "0,6", "0,8"])
    ax.set_xlabel("xác suất dự đoán trung bình", fontsize=11)
    ax.set_ylabel("tỉ lệ rời đi thật", fontsize=11)
    ax.tick_params(labelsize=10.5)
    ax.legend(loc="upper left", fontsize=10.5, frameon=False)
    eps = np.finfo(float).eps  # the clip sklearn's log_loss applies
    pi = np.clip(probs["iso"], eps, 1 - eps)
    ll_iso = -(yv * np.log(pi) + (1 - yv) * np.log(1 - pi))
    worst = int(ll_iso.argmax())
    assert f"{log_loss(yv, probs['iso']):.4f}" == rec["Regression"][1] == f"{ll_iso.mean():.4f}"
    assert len(sig.calibrated_classifiers_) == 1  # FrozenEstimator: one Platt curve, quoted in the lesson
    platt = sig.calibrated_classifiers_[0].calibrators[0]
    save(fig, G, "cal-curve", raw_pred=[round(float(v), 3) for v in m], raw_true=[round(float(v), 3) for v in t],
         platt_pred=[round(float(v), 3) for v in m2], platt_true=[round(float(v), 3) for v in t2], group_size=32,
         raw_share_below_0_1=round(float((probs["raw"] < 0.1).mean()), 3),
         platt_range=[round(float(probs["sig"].min()), 3), round(float(probs["sig"].max()), 3)],
         platt_curve={"slope": round(float(-platt.a_), 2), "intercept": round(float(-platt.b_), 2)},
         isotonic_levels=int(len(np.unique(probs["iso"]))),
         isotonic_worst={"p": float(probs["iso"][worst]), "y": int(yv[worst]), "nats": round(float(ll_iso[worst]), 2),
                         "share_of_total": round(float(ll_iso[worst] / ll_iso.sum()), 3),
                         "log_loss_without_it": round(float(np.delete(ll_iso, worst).mean()), 4)})


# ---------------------------------------------------------------- ml-20 imbalanced learning

def _ml20_logreg_costs():
    """OOF and test predictions of the plain logistic regression in ml-20, rebuilt as in the example."""
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    ns = example("ml-advanced", "ml-20")
    df = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int).to_numpy()
    X_dev, X_te, y_dev, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    num = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat = ["contract_type", "payment_method"]

    def make(cw):
        prep = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
                                  ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
        return Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, class_weight=cw, random_state=42))])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # HistGB with balanced weights, before and after Platt calibration, as in the example's last two rows.
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier

    def make_hgb():
        prep = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
                                  ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
        return Pipeline([("prep", prep), ("clf", HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=15,
                                                                               class_weight="balanced", random_state=42))])

    hb = make_hgb().fit(X_dev, y_dev).predict_proba(X_te)[:, 1]
    hc = CalibratedClassifierCV(make_hgb(), method="sigmoid", cv=cv).fit(X_dev, y_dev).predict_proba(X_te)[:, 1]
    hgb = {"balanced": {"mean_prob": round(float(hb.mean()), 3), "flagged_at_0_5": int((hb >= 0.5).sum())},
           "calibrated": {"mean_prob": round(float(hc.mean()), 3), "flagged_at_0_5": int((hc >= 0.5).sum())},
           "test_rate": round(float(y_te.mean()), 4)}
    res = {"hgb": hgb}
    for cw in (None, "balanced"):
        oof = np.zeros(len(y_dev))
        for tr, va in cv.split(X_dev, y_dev):
            oof[va] = make(cw).fit(X_dev.iloc[tr], y_dev[tr]).predict_proba(X_dev.iloc[va])[:, 1]
        p = make(cw).fit(X_dev, y_dev).predict_proba(X_te)[:, 1]
        res[cw] = {"oof": oof, "test": p, "tau": ns["sweep_optimal_thresholds"](y_dev, oof, 1.0, 6.0)}
    return ns, y_dev, y_te, res


def _confusion(y, p, tau):
    pred = (p >= tau).astype(int)
    return {"TP": int(((pred == 1) & (y == 1)).sum()), "FP": int(((pred == 1) & (y == 0)).sum()),
            "FN": int(((pred == 0) & (y == 1)).sum()), "TN": int(((pred == 0) & (y == 0)).sum())}


@figure(G)
def imb_cost_fig() -> None:
    """Business cost (FP + 6 FN) per 100 customers against the threshold, out-of-fold and on test."""
    ns, y_dev, y_te, res = _ml20_logreg_costs()
    out = recorded_stdout("ml-advanced", "ml-20")
    rows = {" ".join(l.split()[:2]): l.split() for l in out.splitlines() if l.strip().startswith("LogReg (")}
    d, b = res[None], res["balanced"]

    def cost(y, p, t):
        c = _confusion(y, p, t)
        return c["FP"] + 6 * c["FN"]

    for key, r in (("LogReg (default)", d), ("LogReg (balanced)", b)):
        rec = rows[key]
        assert rec[5] == f"{cost(y_te, r['test'], 0.5):.1f}" and rec[6] == f"{r['tau']['tau_f2']:.3f}", rec
        assert rec[8] == f"{cost(y_te, r['test'], r['tau']['tau_cost']):.1f}", rec
    grid = np.linspace(0.05, 0.95, 181)
    oof_c = np.array([cost(y_dev, d["oof"], t) for t in grid]) * 100 / len(y_dev)
    te_c = np.array([cost(y_te, d["test"], t) for t in grid]) * 100 / len(y_te)
    star = 1 / 7
    fig, ax = new(3.7, 3.0)
    ax.plot(grid, oof_c, color=BLUE, lw=1.8, label=f"ngoài fold ({len(y_dev)} khách)")
    ax.plot(grid, te_c, color=ORANGE, lw=1.8, ls="--", label=f"tập test ({len(y_te)} khách)")
    ax.axvline(star, color=INK, lw=1, ls=":")
    ax.text(star + 0.012, 168, "1/7", fontsize=10.5)
    ax.axvline(0.5, color=MUTED, lw=1, ls=":")
    ax.text(0.512, 168, "0,5", fontsize=10.5, color=MUTED)
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0, 180)
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9], ["0,1", "0,3", "0,5", "0,7", "0,9"])
    ax.set_xlabel("ngưỡng gắn cờ rời mạng", fontsize=11)
    ax.set_ylabel("chi phí trên 100 khách", fontsize=11)
    ax.tick_params(labelsize=10.5)
    ax.legend(loc="lower right", fontsize=10, frameon=False)
    save(fig, G, "imb-cost", tau_cost_oof=d["tau"]["tau_cost"], theory=round(star, 4),
         test_at_0_5=_confusion(y_te, d["test"], 0.5), test_at_tau=_confusion(y_te, d["test"], d["tau"]["tau_cost"]),
         test_at_theory=_confusion(y_te, d["test"], star),
         balanced={"tau_cost_oof": b["tau"]["tau_cost"], "test_at_tau": _confusion(y_te, b["test"], b["tau"]["tau_cost"]),
                   "test_at_theory": _confusion(y_te, b["test"], star), "mean_test_prob": round(float(b["test"].mean()), 3)},
         plain_mean_test_prob=round(float(d["test"].mean()), 3), dev_counts=[int((y_dev == 0).sum()), int(y_dev.sum())],
         histgb_balanced_vs_calibrated=res["hgb"])


@figure(G)
def imb_smote_fig() -> None:
    """PR-AUC of SMOTE applied before CV, inside each training fold, and on the untouched test set."""
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    ns = example("ml-advanced", "ml-20")
    out = recorded_stdout("ml-advanced", "ml-20")
    r = ns["compare_leaky_vs_cv_safe_smote"](42)
    for k, v in r.items():
        assert f"  {k}: {v}" in out, k
    X, y = make_classification(n_samples=1600, n_features=12, n_informative=7, n_redundant=2, weights=[0.95, 0.05],
                               flip_y=0.01, random_state=42)
    X_dev, X_te, y_dev, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    _, y_leaky = ns["smote_in_fold"](StandardScaler().fit_transform(X_dev), y_dev, random_state=42)
    bars = [("SMOTE\ntrước CV", r["leaky_before_cv"]["cv_pr_auc"], float(y_leaky.mean()), len(y_leaky)),
            ("SMOTE\ntrong fold", r["cv_safe_in_fold"]["cv_pr_auc"], float(y_dev.mean()), len(y_dev)),
            ("tập test\nchưa đụng", r["test_honest"]["test_pr_auc"], float(y_te.mean()), len(y_te))]
    fig, ax = new(3.6, 3.0)
    x = np.arange(len(bars))
    for xi, (lab, v, base, n) in zip(x, bars):
        ax.bar(xi, v, width=0.55, color=ORANGE if xi == 0 else BLUE)
        ax.text(xi, v + 0.02, f"{v:.2f}".replace(".", ","), ha="center", fontsize=11)
        ax.plot([xi - 0.34, xi + 0.34], [base, base], color=INK, lw=2)
    ax.plot([], [], color=INK, lw=2, label="mức của đoán bừa")
    ax.set_xticks(x, [b[0] for b in bars], fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,5", "0,75", "1"])
    ax.set_ylabel("PR-AUC", fontsize=11)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.legend(loc="upper right", fontsize=10, frameon=False)
    save(fig, G, "imb-smote", bars={b[0].replace("\n", " "): {"pr_auc": b[1], "positive_share": round(b[2], 3), "rows": b[3]}
                                    for b in bars})
