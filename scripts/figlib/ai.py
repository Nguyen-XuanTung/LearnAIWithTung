"""Figures for AI căn bản (ai-01 to ai-08). Data is seeded and self-made, or the exact counts of the lesson."""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from . import BLUE, BLUE_TINT, GREEN, GREEN_TINT, INK, MUTED, ORANGE, ORANGE_TINT, figure, new, pct, save
from .ml import curved_dataset, knn_vote

G = "ai"
GREY_TINT = "#f1efea"


def box(ax, x, y, w, h, text, fc=GREY_TINT, ec="#b8b2a7", size=10.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.3))


def vn(v: float, digits: int = 2) -> str:
    s = f"{v:.{digits}f}".rstrip("0").rstrip(".")
    return s.replace("-", "−").replace(".", ",")


# ---------------------------------------------------------------- ai-01

@figure(G)
def rules_vs_learning_fig() -> None:
    """Who writes the rule: the programmer, or the learning algorithm from labelled examples."""
    fig, ax = new(4.6, 3.3)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.text(0.1, 6.85, "Lập trình thông thường", fontsize=11.5, fontweight="bold", va="center")
    box(ax, 0.1, 4.75, 2.9, 1.5, "Quy tắc\ndo người viết")
    box(ax, 0.1, 3.95, 2.9, 0.65, "Email mới", size=10)
    box(ax, 4.0, 4.3, 2.4, 1.5, "Chương\ntrình")
    box(ax, 7.3, 4.3, 2.6, 1.5, "Rác hay\nkhông", fc=BLUE_TINT, ec=BLUE)
    arrow(ax, (3.05, 5.2), (3.95, 5.1))
    arrow(ax, (3.05, 4.25), (3.95, 4.7))
    arrow(ax, (6.45, 5.05), (7.25, 5.05))
    ax.text(0.1, 3.05, "Học máy", fontsize=11.5, fontweight="bold", va="center")
    box(ax, 0.1, 0.95, 2.9, 1.5, "10.000 email")
    box(ax, 0.1, 0.15, 2.9, 0.65, "Nhãn đúng", size=10)
    box(ax, 4.0, 0.5, 2.4, 1.5, "Thuật toán\nhọc")
    box(ax, 7.3, 0.5, 2.6, 1.5, "Quy tắc\n(mô hình)", fc=ORANGE_TINT, ec=ORANGE)
    arrow(ax, (3.05, 1.4), (3.95, 1.3))
    arrow(ax, (3.05, 0.45), (3.95, 0.9))
    arrow(ax, (6.45, 1.25), (7.25, 1.25))
    save(fig, G, "rules-vs-learning", kind="sơ đồ khái niệm, không có số liệu")


# ---------------------------------------------------------------- ai-02

def students_two_features(seed: int = 7):
    """Self-made: 120 students, weekly study hours and mid-term score, pass label from a noisy rule."""
    rng = np.random.default_rng(seed)
    centres = [(3.0, 4.0), (6.5, 6.0), (8.5, 8.3)]
    pts = np.vstack([rng.normal(c, (0.9, 0.9), size=(40, 2)) for c in centres])
    passed = (pts[:, 0] * 0.55 + pts[:, 1] * 0.75 + rng.normal(0, 0.8, len(pts))) > 7.6
    return pts, passed


@figure(G)
def supervised_clusters_fig() -> None:
    from sklearn.cluster import KMeans

    pts, passed = students_two_features()
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(pts)
    # Number the clusters left to right so the picture does not depend on KMeans' internal order.
    order = np.argsort(km.cluster_centers_[:, 0])
    rank = np.empty(3, dtype=int)
    rank[order] = np.arange(3)
    cluster = rank[km.labels_]
    for name, title in (("supervised", "Có nhãn: đỗ hoặc trượt"), ("clusters", "Không nhãn: K-Means chia 3 nhóm")):
        fig, ax = new(3.3, 3.4)
        if name == "supervised":
            ax.scatter(pts[passed, 0], pts[passed, 1], s=26, marker="o", color=BLUE, edgecolor="white", lw=0.6, label="đỗ")
            ax.scatter(pts[~passed, 0], pts[~passed, 1], s=26, marker="s", color=ORANGE, edgecolor="white", lw=0.6,
                       label="trượt")
        else:
            for c, (colour, marker) in enumerate([(BLUE, "o"), (ORANGE, "s"), (GREEN, "^")]):
                m = cluster == c
                ax.scatter(pts[m, 0], pts[m, 1], s=26, marker=marker, color=colour, edgecolor="white", lw=0.6,
                           label=f"nhóm {c + 1}")
        ax.legend(loc="upper left", fontsize=9.5, handletextpad=0.2, borderaxespad=0.1)
        ax.set_xlim(0, 11)
        ax.set_ylim(1, 11)
        ax.set_xlabel("Giờ tự học mỗi tuần")
        ax.set_ylabel("Điểm giữa kỳ")
        ax.set_title(title, loc="left", fontsize=11.5)
        save(fig, G, f"ai02-{name}", n=int(len(pts)), passed=int(passed.sum()),
             cluster_sizes=[int((cluster == c).sum()) for c in range(3)], data="tự sinh, seed 7")


# ---------------------------------------------------------------- ai-03

@figure(G)
def class_vs_reg_fig() -> None:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    pts, passed = students_two_features()
    clf = LogisticRegression().fit(pts, passed)
    fig, ax = new(3.3, 3.4)
    gx, gy = np.meshgrid(np.linspace(0, 11, 221), np.linspace(1, 11, 201))
    prob = clf.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape)
    ax.contourf(gx, gy, prob >= 0.5, levels=[-0.5, 0.5, 1.5], colors=[ORANGE_TINT, BLUE_TINT])
    ax.contour(gx, gy, prob, levels=[0.5], colors=[MUTED], linewidths=1.3)
    ax.scatter(pts[passed, 0], pts[passed, 1], s=24, marker="o", color=BLUE, edgecolor="white", lw=0.6)
    ax.scatter(pts[~passed, 0], pts[~passed, 1], s=24, marker="s", color=ORANGE, edgecolor="white", lw=0.6)
    ax.set_xlim(0, 11)
    ax.set_ylim(1, 11)
    ax.set_xlabel("Giờ tự học mỗi tuần")
    ax.set_ylabel("Điểm giữa kỳ")
    ax.set_title("Phân loại: đỗ hay trượt", loc="left", fontsize=11.5)
    acc = float(clf.score(pts, passed))
    save(fig, G, "ai03-classification", train_acc=round(acc, 3), data="tự sinh, seed 7")

    # Regression: final score from study hours, 25 self-made students.
    rng = np.random.default_rng(11)
    hours = rng.uniform(1, 10, 25)
    score = np.clip(3.2 + 0.6 * hours + rng.normal(0, 0.9, 25), 0, 10)
    reg = LinearRegression().fit(hours[:, None], score)
    pred = reg.predict(hours[:, None])
    fig, ax = new(3.3, 3.4)
    for h, s, p in zip(hours, score, pred):
        ax.plot([h, h], [s, p], color=ORANGE, lw=1.1, zorder=1)
    ax.scatter(hours, score, s=24, color=BLUE, edgecolor="white", lw=0.6, zorder=3)
    xs = np.linspace(0.5, 10.5, 2)
    ax.plot(xs, reg.predict(xs[:, None]), color=INK, lw=1.8, zorder=2)
    ax.set_xlim(0, 11)
    ax.set_ylim(1, 11)
    ax.set_xlabel("Giờ tự học mỗi tuần")
    ax.set_ylabel("Điểm cuối kỳ")
    ax.set_title("Hồi quy: bao nhiêu điểm", loc="left", fontsize=11.5)
    mae = float(np.mean(np.abs(score - pred)))
    save(fig, G, "ai03-regression", mae=round(mae, 3), slope=round(float(reg.coef_[0]), 3), data="tự sinh, seed 11")


# ---------------------------------------------------------------- ai-04

@figure(G)
def split_fig() -> None:
    """1,000 samples drawn to scale; the roles go in a key below, where the narrow parts have room."""
    from matplotlib.patches import Rectangle

    fig, ax = new(4.6, 1.9)
    parts = [("Train", "mô hình học từ đây", 700, BLUE_TINT, BLUE), ("Validation", "so sánh, chọn cài đặt", 150, GREEN_TINT, GREEN),
             ("Test", "đo một lần ở cuối", 150, ORANGE_TINT, ORANGE)]
    x = 0
    for i, (name, role, n, fc, ec) in enumerate(parts):
        ax.add_patch(Rectangle((x + 3, 2.0), n - 6, 1.0, fc=fc, ec=ec, lw=1.3))
        ax.text(x + n / 2, 2.5, str(n), ha="center", va="center", fontsize=11.5, fontweight="bold")
        y = 1.35 - i * 0.55
        ax.add_patch(Rectangle((0, y - 0.17), 48, 0.34, fc=fc, ec=ec, lw=1.1))
        ax.text(70, y, f"{name}: {role}", ha="left", va="center", fontsize=10.5)
        x += n
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 3.05)
    ax.axis("off")
    save(fig, G, "ai04-split", train=700, validation=150, test=150)


@figure(G)
def kfold_fig() -> None:
    fig, ax = new(4.6, 2.5)
    k = 5
    for r in range(k):
        y = k - 1 - r
        for c in range(k):
            val = c == r
            ax.add_patch(FancyBboxPatch((c + 0.06, y + 0.14), 0.88, 0.72, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=GREEN_TINT if val else BLUE_TINT, ec=GREEN if val else BLUE, lw=1.1))
            ax.text(c + 0.5, y + 0.5, "kiểm" if val else "học", ha="center", va="center", fontsize=9.5,
                    color=INK if val else MUTED, fontweight="bold" if val else "normal")
        ax.text(-0.12, y + 0.5, f"Lần {r + 1}", ha="right", va="center", fontsize=10.5)
    ax.text(k + 0.15, k / 2, "lấy trung bình\n5 lần đo", ha="left", va="center", fontsize=10.5, color=INK)
    ax.set_xlim(-1.3, k + 1.9)
    ax.set_ylim(0, k)
    ax.axis("off")
    save(fig, G, "ai04-kfold", folds=k)


# ---------------------------------------------------------------- ai-05

@figure(G)
def overfit_curve_fig() -> None:
    """Accuracy on the 60 training points and on 200 new points for K = 1..59, the knn-regions sim data."""
    train = curved_dataset(60, 3)
    test = curved_dataset(200, 99)
    ks = list(range(1, 60, 2))
    acc_tr, acc_te = [], []
    for k in ks:
        acc_tr.append(np.mean([knn_vote(train, x, y, k) == lab for x, y, lab in train]))
        acc_te.append(np.mean([knn_vote(train, x, y, k) == lab for x, y, lab in test]))
    table = {k: (round(float(acc_tr[ks.index(k)]), 3), round(float(acc_te[ks.index(k)]), 3)) for k in (1, 9, 59)}
    # The same numbers as the table in ai-05.
    assert table == {1: (1.0, 0.825), 9: (0.917, 0.885), 59: (0.517, 0.55)}, table
    fig, ax = new(4.6, 3.0)
    ax.plot(ks, acc_tr, color=BLUE, marker="o", ms=4, label="trên 60 điểm đã học")
    ax.plot(ks, acc_te, color=ORANGE, marker="s", ms=4, label="trên 200 điểm mới")
    for k in (1, 9, 59):
        ax.axvline(k, color="#ebe8e1", lw=1, zorder=0)
    for k, dx in ((1, 0.6), (9, 0.6), (59, -6.5)):
        ax.text(k + dx, 1.045, f"K = {k}", fontsize=10, color=MUTED, va="center")
    ax.set_ylim(0.45, 1.07)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["50%", "60%", "70%", "80%", "90%", "100%"])
    ax.set_xlabel("Số láng giềng K")
    ax.set_ylabel("Đoán đúng")
    ax.legend(loc="lower left", fontsize=10)
    save(fig, G, "ai05-curve", table=table, data="curvedDataset(60, 3) và curvedDataset(200, 99) như mô phỏng knn-regions")


# ---------------------------------------------------------------- ai-06

@figure(G)
def confusion_two_fig() -> None:
    """The two models of ai-06 on 1,000 students, 50 of whom drop out."""
    models = [("Luôn nói không bỏ", 0, 0, 50, 950), ("Mô hình đánh dấu 80 bạn", 40, 40, 10, 910)]
    # Narrow on purpose: phones show the image about 350 px wide, so fewer inches means larger text.
    fig, axes = new(3.9, 2.55, ncols=2)
    meta = {}
    for ax, (title, tp, fp, fn, tn) in zip(axes, models):
        cells = [[tp, fp], [fn, tn]]
        names = [["bắt được", "báo nhầm"], ["bỏ sót", "đúng"]]
        for r in range(2):
            for c in range(2):
                good = (r, c) in ((0, 0), (1, 1))
                ax.add_patch(FancyBboxPatch((c + 0.05, 1 - r + 0.05), 0.9, 0.9, boxstyle="round,pad=0,rounding_size=0.06",
                                            fc=BLUE_TINT if good else ORANGE_TINT, ec="white"))
                ax.text(c + 0.5, 1 - r + 0.58, f"{cells[r][c]:,}".replace(",", "."), ha="center", va="center",
                        fontsize=13, fontweight="bold")
                ax.text(c + 0.5, 1 - r + 0.25, names[r][c], ha="center", va="center", fontsize=9, color=INK)
        acc = (tp + tn) / 1000
        recall = tp / (tp + fn)
        precision = tp / (tp + fp) if tp + fp else None
        ax.text(1, -0.22, f"accuracy {pct(acc)}\nrecall {pct(recall)}", ha="center", va="top", fontsize=10.5,
                linespacing=1.3)
        ax.text(0.5, 2.12, "bỏ thật", ha="center", fontsize=9.5, color=MUTED)
        ax.text(1.5, 2.12, "không bỏ", ha="center", fontsize=9.5, color=MUTED)
        ax.set_title(title.replace("Mô hình đánh dấu 80 bạn", "Đánh dấu 80 bạn"), fontsize=11, pad=16)
        ax.set_xlim(0, 2)
        ax.set_ylim(-0.9, 2.1)
        ax.set_aspect("equal")
        ax.axis("off")
        meta[title] = {"accuracy": acc, "recall": recall, "precision": precision}
    axes[0].text(-0.08, 1.5, "nói bỏ", ha="right", va="center", fontsize=9.5, color=MUTED)
    axes[0].text(-0.08, 0.5, "nói không", ha="right", va="center", fontsize=9.5, color=MUTED)
    fig.subplots_adjust(wspace=0.35)
    save(fig, G, "ai06-confusion", **{"models": meta})


# ---------------------------------------------------------------- ai-07

@figure(G)
def leakage_timeline_fig() -> None:
    fig, ax = new(4.6, 2.6)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.plot([0.3, 9.7], [2.2, 2.2], color=MUTED, lw=1.6)
    marks = [(1.0, "Nhập học"), (3.6, "Tuần 4:\ncần dự đoán"), (6.6, "Cuối kỳ"), (9.0, "Sau khi\nđã bỏ học")]
    for x, label in marks:
        ax.add_patch(Circle((x, 2.2), 0.13, fc=BLUE if "dự đoán" in label else "white", ec=BLUE if "dự đoán" in label else MUTED,
                            lw=1.4, zorder=3))
        ax.text(x, 2.65, label, ha="center", va="bottom", fontsize=10, fontweight="bold" if "dự đoán" in label else "normal")
    ax.axvspan(0.3, 3.6, ymin=0.12, ymax=0.44, color=BLUE_TINT, zorder=0)
    ax.text(1.95, 1.2, "được dùng:\nvắng tới tuần 4", ha="center", va="center", fontsize=9.5, linespacing=1.15)
    ax.axvspan(3.6, 9.7, ymin=0.12, ymax=0.44, color=ORANGE_TINT, zorder=0)
    ax.text(6.6, 1.2, "rò rỉ: tổng buổi vắng cả kỳ,\n\"đã làm thủ tục thôi học\"", ha="center", va="center",
            fontsize=9.5, linespacing=1.15)
    ax.plot([3.6, 3.6], [0.45, 2.05], color=BLUE, lw=1.4, ls="--")
    save(fig, G, "ai07-timeline", kind="sơ đồ thời gian, không có số liệu")


# ---------------------------------------------------------------- ai-08

@figure(G)
def neuron_fig() -> None:
    x = np.array([2.0, 1.0])
    w = np.array([0.5, -1.0])
    b = 0.5
    z = float(x @ w + b)
    fig, ax = new(4.6, 2.5)
    ax.set_xlim(-0.3, 6.6)
    ax.set_ylim(0.0, 2.7)
    ax.set_aspect("equal")
    ax.axis("off")
    ins = [(0.4, 2.2), (0.4, 0.5)]
    neuron = (3.4, 1.35)
    out = (5.9, 1.35)
    for (px, py), xv, wv in zip(ins, x, w):
        ax.plot([px, neuron[0]], [py, neuron[1]], color="#b8b2a7", lw=1.4, zorder=1)
        mx, my = px + (neuron[0] - px) * 0.45, py + (neuron[1] - py) * 0.45
        ax.text(mx, my + 0.02, f"× {vn(wv, 1)}", ha="center", va="center", fontsize=11,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"), zorder=2)
        ax.add_patch(Circle((px, py), 0.34, fc="white", ec=MUTED, lw=1.5, zorder=3))
        ax.text(px, py, vn(xv), ha="center", va="center", fontsize=12.5, fontweight="bold", zorder=4)
    r = 0.85
    ax.add_patch(Circle(neuron, r, fc=BLUE_TINT, ec=BLUE, lw=1.6, zorder=3))
    ax.text(neuron[0], neuron[1] + 0.17, f"z = {vn(z)}", ha="center", va="center", fontsize=11.5, fontweight="bold", zorder=4)
    ax.text(neuron[0], neuron[1] - 0.3, f"b = {vn(b)}", ha="center", va="center", fontsize=9.5, color=MUTED, zorder=4)
    ax.plot([neuron[0] + r, out[0] - 0.36], [neuron[1], out[1]], color="#b8b2a7", lw=1.4)
    ax.text((neuron[0] + out[0]) / 2 + 0.12, neuron[1] + 0.25, "ReLU", ha="center", fontsize=10, color=MUTED)
    ax.add_patch(Circle(out, 0.36, fc=ORANGE_TINT, ec=ORANGE, lw=1.5, zorder=3))
    ax.text(out[0], out[1], vn(max(z, 0.0)), ha="center", va="center", fontsize=12.5, fontweight="bold", zorder=4)
    save(fig, G, "ai08-neuron", x=x.tolist(), w=w.tolist(), b=b, z=z, out=max(z, 0.0))
