"""Figures for Machine Learning lessons (ml-fundamentals, model-evaluation, ml-advanced, unsupervised)."""

from __future__ import annotations

import math

import numpy as np

from . import BLUE, BLUE_TINT, GRID, INK, MUTED, ORANGE, ORANGE_TINT, example, figure, new, pct, save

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
