"""Figures for Computer Vision lessons.

Pictures come from public/images/xla/samples/ (scikit-image data, licences in LICENSES.md there) or are
drawn by code. Every processed panel is the output of the lesson's own example functions.
"""

from __future__ import annotations

import contextlib
import io
import json

import numpy as np
from PIL import Image

from . import ROOT, example, figure, new, save

G = "cv"
SAMPLES = ROOT / "public" / "images" / "xla" / "samples"


def recorded_stdout(lesson: str) -> str:
    """stdout of a lesson's example as verify_examples.py recorded it."""
    path = ROOT / "src" / "generated" / "examples" / f"{lesson}.json"
    return json.loads(path.read_text(encoding="utf-8"))["stdout"]


def run_checked(lesson: str, fn_name: str, *args: object) -> object:
    """Call one function of the lesson's example and check that every line it prints was recorded."""
    ns = example("computer-vision", lesson)
    out = recorded_stdout(lesson)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = ns[fn_name](*args)
    for line in buf.getvalue().splitlines():
        if line.strip():
            assert line in out, line
    return res


def sample(name: str) -> np.ndarray:
    """A licensed sample picture as an (H, W, 3) uint8 RGB array."""
    return np.array(Image.open(SAMPLES / name).convert("RGB"))


# ---------------------------------------------------------------- cv-01


@figure(G)
def cv01_channels_fig() -> None:
    """A photo, the same bytes shown as BGR, channel 0 after permute and after a wrong reshape."""
    run_checked("cv-01", "main")
    ns = example("computer-vision", "cv-01")
    img = sample("coffee.png")
    bgr = img[:, :, ::-1]  # what cv2.imread hands back for the same file
    right = ns["to_nchw"](img)[0, 0].numpy()
    wrong = ns["wrong_reshape_nchw"](img)[0, 0].numpy()
    assert right.shape == wrong.shape == img.shape[:2]

    panels = [
        (img, "ảnh RGB (H, W, 3)", None),
        (bgr, "BGR hiện như RGB", None),
        (right, "kênh 0 sau permute", "gray"),
        (wrong, "kênh 0 sau reshape sai", "gray"),
    ]
    fig, axes = new(3.9, 3.2, nrows=2, ncols=2)
    for ax, (data, title, cmap) in zip(axes.ravel(), panels):
        if cmap:
            ax.imshow(data, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        else:
            ax.imshow(data, interpolation="nearest")
        ax.set_title(title, fontsize=9.5, fontweight="normal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    save(fig, G, "cv-image-channels", source="public/images/xla/samples/coffee.png (Rachel Michetti, CC0)",
         shape=list(img.shape))


# ---------------------------------------------------------------- cv-08

_CV08: dict = {}


def _cv08_run() -> dict:
    """Run the cv-08 example once (same order as its main) and keep what the figures need."""
    if not _CV08:
        run_checked("cv-08", "demo_5x5_bgr_to_nchw")
        run_checked("cv-08", "verify_hand_worked_example")
        res = run_checked("cv-08", "train_and_evaluate_pipeline")
        _CV08.update(res)
        _CV08["names"] = example("computer-vision", "cv-08")["CLASS_NAMES"]
    return _CV08


def _rgb(img_bgr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img_bgr[:, :, ::-1])


def _occluded(img: np.ndarray) -> bool:
    """True if the image holds the generator's flat 10x10 occlusion patch (100 identical pixels)."""
    _, counts = np.unique(img.reshape(-1, 3), axis=0, return_counts=True)
    return bool(counts.max() >= 100)


def _thumb(ax, img: np.ndarray) -> None:
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


@figure(G)
def cv08_data_fig() -> None:
    """One test image per class as RGB, and the same image when BGR is fed to the model."""
    r = _cv08_run()
    d, names = r["data"], r["names"]
    picks = []
    for c in range(len(names)):
        ok = [int(i) for i in np.where((d["y_te"] == c) & (d["drawn_te"] == c))[0]
              if not _occluded(d["x_te_bgr"][i])]
        idx = ok[0]
        picks.append(idx)
    fig, axes = new(4.6, 2.45, nrows=2, ncols=5)
    for c, idx in enumerate(picks):
        img = d["x_te_bgr"][idx]
        _thumb(axes[0, c], _rgb(img))
        _thumb(axes[1, c], img)  # BGR bytes shown as RGB: what the model gets without cvtColor
        axes[0, c].set_title(f"{c}: {names[c]}", fontsize=7.5, fontweight="normal")
    axes[0, 0].set_ylabel("RGB đúng", fontsize=8.5)
    axes[1, 0].set_ylabel("quên đổi BGR", fontsize=8.5)
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    save(fig, G, "cv-classify-data", test_indices=picks,
         bgr_top1=round(float(r["bgr"]["top1_acc"]), 2))


@figure(G)
def cv08_confusion_fig() -> None:
    """Test confusion matrix of the run recorded on Windows."""
    from matplotlib.patches import FancyBboxPatch

    from . import BLUE_TINT, INK, MUTED, ORANGE_TINT

    r = _cv08_run()
    cm = r["test"]["confusion_matrix"]
    n = cm.shape[0]
    fig, ax = new(3.3, 3.3)
    for i in range(n):
        for j in range(n):
            v = int(cm[i, j])
            fc = BLUE_TINT if i == j else (ORANGE_TINT if v else "#f6f4ef")
            ax.add_patch(FancyBboxPatch((j + 0.05, n - 1 - i + 0.05), 0.9, 0.9,
                                        boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec="white"))
            ax.text(j + 0.5, n - 1 - i + 0.5, str(v), ha="center", va="center", fontsize=11,
                    fontweight="bold" if v else "normal", color=INK if v else MUTED)
    for k in range(n):
        ax.text(k + 0.5, n + 0.15, str(k), ha="center", va="bottom", fontsize=9.5, color=MUTED)
        ax.text(-0.15, n - 1 - k + 0.5, str(k), ha="right", va="center", fontsize=9.5, color=MUTED)
    ax.text(n / 2, n + 0.65, "lớp đoán", ha="center", va="bottom", fontsize=9.5)
    ax.text(-0.75, n / 2, "lớp thật", ha="center", va="center", rotation=90, fontsize=9.5)
    ax.set_xlim(-0.9, n + 0.05)
    ax.set_ylim(-0.05, n + 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, G, "cv-classify-confusion", confusion=cm.tolist(),
         top1=round(float(r["test"]["top1_acc"]), 2), best_epoch=int(r["best_epoch"]))


@figure(G)
def cv08_errors_fig() -> None:
    """The four test errors the model was most sure of, with label, prediction and the shape actually drawn."""
    r = _cv08_run()
    d, names = r["data"], r["names"]
    errs = r["test"]["top_errors"]
    fig, axes = new(3.3, 4.05, nrows=2, ncols=2)
    meta = []
    for ax, e in zip(axes.ravel(), errs):
        _thumb(ax, _rgb(d["x_te_bgr"][e["index"]]))
        drawn = names[int(d["drawn_te"][e["index"]])]
        ax.set_title(f"nhãn {names[e['true']]}\nđoán {names[e['pred']]} {e['pred_prob']:.2f}".replace(".", ","),
                     fontsize=7.5, fontweight="normal", linespacing=1.25)
        meta.append({"index": e["index"], "label": names[e["true"]], "pred": names[e["pred"]],
                     "p": round(e["pred_prob"], 2), "drawn": drawn})
    fig.tight_layout(h_pad=1.4, w_pad=0.6)
    save(fig, G, "cv-classify-errors", errors=meta, occluded=[_occluded(d["x_te_bgr"][e["index"]]) for e in errs])


# ---------------------------------------------------------------- cv-09


@figure(G)
def cv09_backbones_fig() -> None:
    """Parameters (conv body and FC head) beside multiply-adds for six torchvision backbones at 224x224."""
    from . import BLUE, MUTED, ORANGE

    rows = run_checked("cv-09", "audit_torchvision_architectures")
    rows = sorted(rows, key=lambda r: r["params"])
    names = [r["name"] for r in rows]
    body = np.array([(r["params"] - r["head_params"]) / 1e6 for r in rows])
    head = np.array([r["head_params"] / 1e6 for r in rows])
    gmacs = np.array([r["macs"] / 1e9 for r in rows])
    y = np.arange(len(rows))

    fig, (a0, a1) = new(4.6, 2.9, ncols=2, sharey=True, gridspec_kw={"width_ratios": [1.35, 1]})
    a0.barh(y, body, color=BLUE, height=0.62, label="thân tích chập")
    a0.barh(y, head, left=body, color=ORANGE, height=0.62, label="phần FC cuối", hatch="///", edgecolor="white", lw=0)
    for i, r in enumerate(rows):
        a0.text(body[i] + head[i] + 2, i, f"{(body[i] + head[i]):.1f}".replace(".", ","), va="center", fontsize=8)
    a0.set_yticks(y, names, fontsize=8.5)
    a0.set_xlabel("triệu tham số", fontsize=9)
    a0.set_xlim(0, 165)
    a0.legend(loc="lower right", fontsize=7.5, frameon=False)
    a1.barh(y, gmacs, color=MUTED, height=0.62)
    for i, g in enumerate(gmacs):
        a1.text(g + 0.15, i, f"{g:.2f}".replace(".", ","), va="center", fontsize=8)
    a1.set_xlabel("tỉ phép nhân-cộng", fontsize=9)
    a1.set_xlim(0, 9.6)
    for a in (a0, a1):
        a.tick_params(axis="x", labelsize=8)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=0.8)
    save(fig, G, "cv-backbones", rows=[{k: v for k, v in r.items()} for r in rows])


# ---------------------------------------------------------------- cv-10


@figure(G)
def cv10_domains_fig() -> None:
    """First image of each Source class and each Target class, drawn by the example's generators."""
    ns = example("computer-vision", "cv-10")
    xs, ys = ns["generate_source_domain_bgr"](n_per_class=100, seed=ns["SEED"])
    xt, yt = ns["generate_target_domain_bgr"](n_per_class=120, seed=ns["SEED"] + 100)
    src_names, tgt_names = ns["SOURCE_CLASSES"], ns["TARGET_CLASSES"]
    fig, axes = new(4.2, 2.65, nrows=2, ncols=4)
    for c, name in enumerate(src_names):
        _thumb(axes[0, c], _rgb(xs[int(np.where(ys == c)[0][0])]))
        axes[0, c].set_title(name, fontsize=8, fontweight="normal")
    for c, name in enumerate(tgt_names):
        _thumb(axes[1, c], _rgb(xt[int(np.where(yt == c)[0][0])]))
        axes[1, c].set_title(name, fontsize=8, fontweight="normal")
    axes[1, 3].axis("off")
    axes[0, 0].set_ylabel("Source", fontsize=8.5)
    axes[1, 0].set_ylabel("Target", fontsize=8.5)
    fig.tight_layout(h_pad=1.1, w_pad=0.3)
    save(fig, G, "cv-transfer-domains", source_classes=src_names, target_classes=tgt_names)


@figure(G)
def cv10_curve_fig() -> None:
    """Test Top-1 against Target images per class for scratch, linear probe and full fine-tuning."""
    from . import BLUE, MUTED, ORANGE

    run_checked("cv-10", "verify_5x5_bgr_to_imagenet")
    run_checked("cv-10", "verify_hand_worked_transfer_math")
    run_checked("cv-10", "verify_resnet18_reference")
    r = run_checked("cv-10", "run_transfer_experiment")
    sizes, curve = r["sizes"], r["curve"]
    x = np.arange(len(sizes))
    fig, ax = new(3.9, 2.7)
    styles = [("full_ft", "fine-tune toàn bộ", BLUE, "o", "-"),
              ("linear_probe", "linear probe", ORANGE, "s", "-"),
              ("scratch", "học từ đầu", MUTED, "D", "--")]
    for key, label, color, marker, ls in styles:
        ax.plot(x, curve[key], color=color, marker=marker, ls=ls, lw=1.6, ms=5, label=label)
    ax.set_xticks(x, [str(n) for n in sizes])
    ax.set_xlabel("số ảnh Target mỗi lớp", fontsize=9)
    ax.set_ylabel("Top-1 trên 180 ảnh Test", fontsize=9)
    ax.set_ylim(0.6, 1.0)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    ax.tick_params(labelsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#ebe8e1", lw=0.8)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, G, "cv-transfer-curve", sizes=sizes, curve={k: [round(v, 3) for v in vals] for k, vals in curve.items()},
         repeats=r["repeats"])


# ---------------------------------------------------------------- cv-11


@figure(G)
def cv11_views_fig() -> None:
    """Train images (narrow), the same images after geometric and colour augmentation, and Test images (wide)."""
    ns = example("computer-vision", "cv-11")
    (tr, ytr), _, (te, yte) = ns["generate_shift_lighting_dataset"]()
    names = ns["CLASS_NAMES"]
    tr_pick = np.stack([tr[int(np.where(ytr == c)[0][0])] for c in range(len(names))])
    te_pick = np.stack([te[int(np.where(yte == c)[0][0])] for c in range(len(names))])
    aug = ns["augmented_view"](tr_pick)
    rows = [("Train", [_rgb(i) for i in tr_pick]), ("Train sau aug", list(aug)), ("Test", [_rgb(i) for i in te_pick])]
    fig, axes = new(4.0, 3.55, nrows=3, ncols=4)
    for r, (label, imgs) in enumerate(rows):
        for c, img in enumerate(imgs):
            _thumb(axes[r, c], img)
            if r == 0:
                axes[r, c].set_title(names[c].replace("_up", "").replace("_", " "), fontsize=7.5, fontweight="normal")
        axes[r, 0].set_ylabel(label, fontsize=8)
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    save(fig, G, "cv-augment-views", classes=names, aug_seed=int(ns["SEED"]))


@figure(G)
def cv11_gap_fig() -> None:
    """Train and Test accuracy of the three strategies, from the run recorded on Windows."""
    from . import BLUE, ORANGE

    run_checked("cv-11", "demo_5x5_bgr_and_flip_bbox")
    run_checked("cv-11", "demo_5x5_mixup_cutmix")
    res = run_checked("cv-11", "run_augmentation_experiment")["results"]
    keys = [("baseline", "không aug"), ("geo_color", "hình học + màu"), ("geo_color_cutmix", "+ Mixup/CutMix")]
    y = np.arange(len(keys))[::-1]
    fig, ax = new(3.9, 2.3)
    h = 0.36
    tr = [res[k]["train_acc"] for k, _ in keys]
    te = [res[k]["test_acc"] for k, _ in keys]
    ax.barh(y + h / 2, tr, height=h, color=BLUE, label="Train")
    ax.barh(y - h / 2, te, height=h, color=ORANGE, label="Test", hatch="///", edgecolor="white", lw=0)
    for yi, a, b in zip(y, tr, te):
        ax.text(a + 0.01, yi + h / 2, f"{a:.2f}".replace(".", ","), va="center", fontsize=8)
        ax.text(b + 0.01, yi - h / 2, f"{b:.2f}".replace(".", ","), va="center", fontsize=8)
    ax.set_yticks(y, [lab for _, lab in keys], fontsize=8.5)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0,25", "0,5", "0,75", "1"], fontsize=8)
    ax.set_xlabel("accuracy", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower right", ncols=2, bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    save(fig, G, "cv-augment-gap", **{k: {"train": round(res[k]["train_acc"], 4), "test": round(res[k]["test_acc"], 4)} for k, _ in keys})


# ---------------------------------------------------------------- cv-12


@figure(G)
def cv12_nms_fig() -> None:
    """The five hand-worked boxes under class-agnostic and class-aware NMS."""
    from matplotlib.patches import Rectangle

    from . import BLUE, INK, ORANGE

    r = run_checked("cv-12", "verify_hand_worked_nms")
    boxes, scores, labels = r["boxes"], r["scores"], r["labels"]
    panels = [("bỏ qua lớp", r["kept_agnostic"]), ("theo lớp", r["kept_aware"])]
    # label anchors inside each kept box, away from its neighbours
    anchor = {0: ("left", "top", 1.2, 1.2), 2: ("right", "bottom", -1.2, -1.2), 3: ("right", "top", -1.2, 1.2)}
    fig, axes = new(4.4, 2.6, ncols=2)
    for ax, (title, kept) in zip(axes, panels):
        kept = set(int(k) for k in kept)
        for i, (b, s, lab) in enumerate(zip(boxes, scores, labels)):
            color = BLUE if lab == 0 else ORANGE
            keep = i in kept
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=color,
                                   lw=2.0 if keep else 0.9, ls="-" if keep else (0, (3, 2)), alpha=1 if keep else 0.7))
            if keep:
                ha, va, dx, dy = anchor[i]
                x = b[0] + dx if ha == "left" else b[2] + dx
                y = b[1] + dy if va == "top" else b[3] + dy
                ax.text(x, y, f"{i}: {s:.2f}".replace(".", ","), ha=ha, va=va, fontsize=7.5, color=color,
                        fontweight="bold")
        ax.set_xlim(6, 76)
        ax.set_ylim(58, 6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{title}: giữ {', '.join(str(k) for k in sorted(kept))}", fontsize=9, fontweight="normal", color=INK)
    fig.tight_layout(w_pad=1.0)
    save(fig, G, "cv-nms-boxes", boxes=boxes.tolist(), scores=scores.tolist(), labels=labels.tolist(),
         kept_agnostic=r["kept_agnostic"].tolist(), kept_aware=r["kept_aware"].tolist())


@figure(G)
def cv12_pr_fig() -> None:
    """Precision and recall after each prediction of class 0, the monotone envelope and the AP area."""
    from . import BLUE, BLUE_TINT, INK

    res = run_checked("cv-12", "verify_hand_worked_map")
    logs = res["logs"][0]
    rec = np.array([row["R"] for row in logs])
    prec = np.array([row["P"] for row in logs])
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    # step envelope: precision mpre[k+1] on (mrec[k], mrec[k+1]]
    xs, ys = [0.0], [mpre[1]]
    for k in range(len(mrec) - 1):
        xs += [mrec[k], mrec[k + 1]]
        ys += [mpre[k + 1], mpre[k + 1]]
    fig, ax = new(3.6, 2.6)
    ax.fill_between(xs, ys, step=None, color=BLUE_TINT, lw=0, label=f"AP = {res['ap_table'][0.5][0]:.4f}".replace(".", ","))
    ax.plot(xs, ys, color=INK, lw=1.2, label="bao giảm dần")
    ax.plot(rec, prec, color=BLUE, marker="o", ls="none", ms=5.5, label="sau mỗi dự đoán")
    for k, (rr, pp) in enumerate(zip(rec, prec), start=1):
        ax.annotate(str(k), (rr, pp), textcoords="offset points", xytext=(6, -3 if k != 2 else 4), fontsize=7.5, color=BLUE)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.08)
    ax.set_xticks([0, 1 / 3, 2 / 3, 1], ["0", "1/3", "2/3", "1"], fontsize=8.5)
    ax.set_yticks([0, 0.5, 1], ["0", "0,5", "1"], fontsize=8.5)
    ax.set_xlabel("recall", fontsize=9)
    ax.set_ylabel("precision", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, G, "cv-map-pr", recall=rec.tolist(), precision=prec.tolist(), ap=round(res["ap_table"][0.5][0], 4))


# ---------------------------------------------------------------- cv-13


def _box(ax, b, color, lw=1.6, ls="-", alpha=1.0, label=None):
    from matplotlib.patches import Rectangle

    ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=color, lw=lw, ls=ls,
                           alpha=alpha, label=label))


def _comma(v: float, nd: int = 4) -> str:
    return f"{v:.{nd}f}".replace(".", ",").replace("-", "\u2212")


@figure(G)
def cv13_anchor_fig() -> None:
    """The 5x5 grid over an 80x80 image, the anchor of cell (2,2), the true box and the decoded prediction."""
    from matplotlib.patches import Rectangle

    from . import BLUE, INK, MUTED, ORANGE, ORANGE_TINT

    r = run_checked("cv-13", "verify_5x5_anchor_hand_worked")
    s = r["stride"]
    row, col = r["cell"]
    a, g, p = r["anchor"], r["gt"], r["decoded"]
    fig, ax = new(3.4, 3.7)
    ax.add_patch(Rectangle((col * s, row * s), s, s, color=ORANGE_TINT, lw=0, label=f"ô ({row},{col})"))
    for k in range(6):
        ax.axhline(k * s, color=MUTED, lw=0.5, alpha=0.5)
        ax.axvline(k * s, color=MUTED, lw=0.5, alpha=0.5)
    _box(ax, a, MUTED, lw=1.4, ls=(0, (4, 2)), label="anchor 32x32")
    _box(ax, g, BLUE, lw=2.0, label="hộp thật")
    _box(ax, p, ORANGE, lw=1.6, ls=(0, (1.2, 1.2)), label="dự đoán đã giải mã")
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cg = ((g[0] + g[2]) / 2, (g[1] + g[3]) / 2)
    ax.plot(*ca, marker="D", color=MUTED, ms=4.5, ls="none")
    ax.plot(*cg, marker="o", color=BLUE, ms=4.5, ls="none")
    ax.annotate("", xy=cg, xytext=ca, arrowprops=dict(arrowstyle="->", color=INK, lw=1.0))
    ax.text(cg[0] + 1.5, cg[1] - 1.5, "(+4, −4)", fontsize=7.5, color=INK, va="bottom")
    ax.set_xlim(0, 80)
    ax.set_ylim(80, 0)
    ax.set_aspect("equal")
    ticks = [0, 16, 32, 48, 64, 80]
    ax.set_xticks(ticks, [str(t) for t in ticks], fontsize=7.5)
    ax.set_yticks(ticks, [str(t) for t in ticks], fontsize=7.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"IoU(anchor, hộp thật) = {_comma(r['iou'])}", fontsize=9, fontweight="normal", color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncols=2)
    fig.tight_layout()
    save(fig, G, "cv-detect-anchor", anchor=a.tolist(), gt=g.tolist(), decoded=[round(float(v), 2) for v in p],
         iou=round(r["iou"], 4), t_star=[round(float(v), 4) for v in r["t_star"]])


@figure(G)
def cv13_detr_fig() -> None:
    """Three query boxes, two true boxes and the Hungarian pairs; the left-over query becomes no-object."""
    from . import BLUE, INK, MUTED, ORANGE

    r = run_checked("cv-13", "verify_detr_matching_hand_worked")
    q, g, cost = r["pred_boxes"], r["gt_boxes"], r["cost_matrix"]
    fig, ax = new(3.4, 3.7)
    for j, b in enumerate(g):
        _box(ax, b, BLUE, lw=2.0, label="hộp thật" if j == 0 else None)
        ax.text(b[2], b[1] - 0.012, f"g{j}", ha="right", va="bottom", fontsize=8, color=BLUE, fontweight="bold")
    for i, b in enumerate(q):
        matched = i not in r["unmatched_queries"]
        _box(ax, b, ORANGE if matched else MUTED, lw=1.5, ls=(0, (3, 2)),
             label=("query được ghép" if i == 0 else None) if matched else "query thừa: no-object")
        ax.text(b[0] + 0.01, b[1] - 0.012, f"q{i}", ha="left", va="bottom", fontsize=8,
                color=ORANGE if matched else MUTED, fontweight="bold")
    for qi, gj in r["pairs"]:
        cq = ((q[qi][0] + q[qi][2]) / 2, (q[qi][1] + q[qi][3]) / 2)
        cg = ((g[gj][0] + g[gj][2]) / 2, (g[gj][1] + g[gj][3]) / 2)
        ax.plot([cq[0], cg[0]], [cq[1], cg[1]], color=INK, lw=0.9)
        ax.plot(*cq, marker="o", color=ORANGE, ms=3.5)
        ax.plot(*cg, marker="o", color=BLUE, ms=3.5)
        low = max(q[qi][3], g[gj][3])
        ax.text(cg[0], low + 0.025, f"C = {_comma(cost[qi, gj])}", ha="center", va="top", fontsize=7.5, color=INK)
    ax.set_xlim(0.05, 0.92)
    ax.set_ylim(0.92, 0.05)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"tổng chi phí nhỏ nhất {_comma(r['total_cost'])}", fontsize=9, fontweight="normal", color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncols=2)
    fig.tight_layout()
    save(fig, G, "cv-detr-match", pairs=[list(p) for p in r["pairs"]], unmatched=r["unmatched_queries"],
         total_cost=round(r["total_cost"], 4))


@figure(G)
def cv13_yolo_fig() -> None:
    """TinyGridYOLO on the first four test images that had duplicate boxes: kept and removed by NMS."""
    from . import ORANGE

    run_checked("cv-13", "demo_5x5_bgr_and_box")
    run_checked("cv-13", "verify_5x5_anchor_hand_worked")
    run_checked("cv-13", "verify_detr_matching_hand_worked")
    r = run_checked("cv-13", "run_architectures_demo")
    ns = example("computer-vision", "cv-13")
    dets = ns["decode_yolo_grid"](r["yolo"]["model"], r["x_te"])
    picks = [i for i, d in enumerate(dets) if len(d["labels"]) > len(d["keep"])][:4]
    imgs = r["images_bgr"][120:]
    names = {0: "vuông", 1: "tròn"}
    fig, axes = new(3.6, 3.9, nrows=2, ncols=2)
    for ax, i in zip(axes.ravel(), picks):
        d = dets[i]
        _thumb(ax, _rgb(imgs[i]))
        for k, b in enumerate(d["boxes"].tolist()):
            if k not in d["keep"]:
                _box(ax, b, ORANGE, lw=1.3, ls=(0, (2, 1.5)))
        for k in d["keep"]:
            b = d["boxes"][k].tolist()
            _box(ax, b, "white", lw=1.5)
            ax.text(b[0] + 0.5, b[1] - 0.8, f"{names[d['labels'][k]]} {_comma(d['scores'][k], 2)}", fontsize=6.5,
                    color="white", va="bottom")
        ax.set_xlim(-0.5, 79.5)
        ax.set_ylim(79.5, -6)
        ax.set_title(f"ảnh test {i}: {len(d['labels'])} hộp, giữ {len(d['keep'])}", fontsize=8, fontweight="normal")
    fig.tight_layout(h_pad=0.8)
    save(fig, G, "cv-detect-yolo", test_images=picks,
         boxes={str(i): {"raw": len(dets[i]["labels"]), "kept": len(dets[i]["keep"])} for i in picks},
         note="Windows run; the Linux CI run gives 80 boxes before NMS instead of 82, 63 after on both")


# ---------------------------------------------------------------- cv-14

_BG_MASK = "#efece6"
_DARK_BLUE = "#14467f"


def _mask_ax(ax, mask: np.ndarray, colors: list[str]) -> None:
    from matplotlib.colors import ListedColormap

    ax.imshow(mask, cmap=ListedColormap(colors), vmin=0, vmax=len(colors) - 1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


@figure(G)
def cv14_tasks_fig() -> None:
    """Two touching circles of one class and a square: the picture, its semantic mask, its instance masks."""
    from . import BLUE, ORANGE

    r = run_checked("cv-14", "semantic_vs_instance_demo")
    inst = np.zeros(r["semantic"].shape, dtype=np.int64)
    inst[r["instances"][0] > 0] = 1
    inst[r["instances"][1] > 0] = 2
    inst[r["square"] > 0] = 3
    fig, axes = new(3.4, 3.9, nrows=3, ncols=1)
    _thumb(axes[0], _rgb(r["image_bgr"]))
    axes[0].set_title("ảnh: hai hình tròn chạm nhau, một hình vuông", fontsize=8.5, fontweight="normal")
    _mask_ax(axes[1], r["semantic"], [_BG_MASK, BLUE, ORANGE])
    axes[1].set_title("semantic: một nhãn cho mọi pixel tròn", fontsize=8.5, fontweight="normal")
    _mask_ax(axes[2], inst, [_BG_MASK, BLUE, _DARK_BLUE, ORANGE])
    axes[2].set_title("instance: mỗi vật một mask riêng", fontsize=8.5, fontweight="normal")
    fig.tight_layout(h_pad=0.6)
    save(fig, G, "cv-seg-tasks", shape=list(r["semantic"].shape), instances=int(r["instances"].shape[0]),
         note="drawn masks, not a model's output")


@figure(G)
def cv14_results_fig() -> None:
    """Four test images, their true masks, TinyUNet's prediction and its prediction when BGR is fed as RGB."""
    from . import BLUE, ORANGE

    run_checked("cv-14", "demo_5x5_prep_and_mask_resize")
    run_checked("cv-14", "verify_hand_worked_example")
    run_checked("cv-14", "semantic_vs_instance_demo")
    run_checked("cv-14", "unet_shapes")
    r = run_checked("cv-14", "train_and_evaluate_pipeline")
    colors = [_BG_MASK, BLUE, ORANGE]
    cols = [("ảnh", None), ("mask thật", "y_te"), ("dự đoán", "pred_rgb"), ("quên BGR", "pred_bgr")]
    picks = list(range(4))
    fig, axes = new(4.2, 4.5, nrows=len(picks), ncols=4)
    for row, i in enumerate(picks):
        for col, (title, key) in enumerate(cols):
            ax = axes[row, col]
            if key is None:
                _thumb(ax, _rgb(r["x_te_bgr"][i]))
            else:
                _mask_ax(ax, r[key][i], colors)
            if row == 0:
                ax.set_title(title, fontsize=8.5, fontweight="normal")
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    save(fig, G, "cv-seg-results", test_images=picks,
         iou_rgb=[round(v, 4) for v in r["test"]["per_class_iou"]],
         iou_bgr=[round(v, 4) for v in r["bgr"]["per_class_iou"]],
         note="Windows run; per-class IoU to two decimals matches the Linux CI run")


# ---------------------------------------------------------------- cv-15

_CV15: dict = {}


def _cv15_run() -> dict:
    if not _CV15:
        run_checked("cv-15", "set_seed")
        run_checked("cv-15", "demo_patch_embedding_equivalence")
        run_checked("cv-15", "verify_hand_worked_vit")
        run_checked("cv-15", "torchvision_vit_check")
        _CV15.update(run_checked("cv-15", "run_experiments"))
    return _CV15


@figure(G)
def cv15_patches_fig() -> None:
    """One test image per class, cut into the 4x4 grid of 8x8 patches that MiniViT reads as tokens."""
    from . import INK

    r = _cv15_run()
    fig, axes = new(3.4, 3.9, nrows=2, ncols=2)
    for ax, c in zip(axes.ravel(), range(4)):
        i = int(np.flatnonzero(r["y_te"] == c)[0])
        _thumb(ax, _rgb(r["x_te_bgr"][i]))
        for k in range(1, 4):
            ax.axhline(k * 8 - 0.5, color="white", lw=0.7, alpha=0.8)
            ax.axvline(k * 8 - 0.5, color="white", lw=0.7, alpha=0.8)
        ax.text(7, 7, "0", color="white", fontsize=7.5, ha="right", va="bottom")
        ax.text(31, 31, "15", color="white", fontsize=7.5, ha="right", va="bottom")
        ax.set_title(f"lớp {c}: {r['class_labels'][c]}", fontsize=8.5, fontweight="normal", color=INK)
    fig.tight_layout(h_pad=0.8)
    save(fig, G, "cv-vit-patches", classes=r["class_labels"], grid="4x4 patches of 8x8 pixels")


@figure(G)
def cv15_pos_fig() -> None:
    """Correct test images per class for MiniViT with and without positional embedding."""
    from . import BLUE, INK, MUTED, ORANGE

    r = _cv15_run()
    pc = r["per_class"]
    x = np.arange(4)
    w = 0.38
    fig, ax = new(3.8, 2.7)
    ax.bar(x - w / 2, [a for a, _, _ in pc], w, color=BLUE, label="có PosEmbed")
    ax.bar(x + w / 2, [b for _, b, _ in pc], w, color="white", ec=ORANGE, hatch="///", lw=1.2, label="không PosEmbed")
    ax.plot([1.55, 3.45], [9, 9], color=MUTED, lw=1.0, ls=(0, (3, 2)), label="đoán mò giữa lớp 2 và 3")
    for xi, (a, b, n) in zip(x, pc):
        ax.text(xi + w / 2, b + 0.3, str(b), ha="center", va="bottom", fontsize=7.5, color=ORANGE)
    ax.set_xticks(x, ["0 cùng đỏ", "1 cùng lam", "2 đỏ trên", "3 lam trên"], fontsize=8)
    ax.set_yticks([0, 9, 18], ["0", "9", "18"], fontsize=8)
    ax.set_ylim(0, 21.5)
    ax.set_ylabel("ảnh test đúng / 18", fontsize=8.5, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncols=2)
    fig.tight_layout()
    save(fig, G, "cv-vit-pos", per_class=[list(t) for t in pc])


@figure(G)
def cv15_attn_fig() -> None:
    """Average attention from [CLS] to each of the 16 patches in MiniViT's last block, on the test set."""
    from matplotlib.colors import LinearSegmentedColormap

    from . import BLUE, INK

    r = _cv15_run()
    a = r["cls_attention"].reshape(4, 4)
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", BLUE])
    fig, ax = new(2.6, 2.7)
    ax.imshow(a, cmap=cmap, vmin=0, vmax=float(a.max()))
    for (i, j), v in np.ndenumerate(a):
        ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=8,
                color="white" if v > 0.6 * a.max() else INK)
    ax.set_xticks(range(4), [str(k) for k in range(4)], fontsize=8)
    ax.set_yticks(range(4), [str(k) for k in range(4)], fontsize=8)
    ax.set_xlabel("cột patch", fontsize=8.5)
    ax.set_ylabel("hàng patch", fontsize=8.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    save(fig, G, "cv-vit-attn", attention=[round(float(v), 4) for v in r["cls_attention"]],
         note="Windows run; the Linux CI run gives other values in the second decimal, patches 0 and 15 still lead")


# ---------------------------------------------------------------- cv-17

_CV17: dict = {}


def _cv17_run() -> dict:
    if not _CV17:
        ns = example("computer-vision", "cv-17")
        out = recorded_stdout("cv-17")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rng = ns["set_seed"](ns["SEED"])
            _CV17["ocr"] = ns["run_ocr_pipeline_demo"](rng)
            _CV17["vec"] = ns["verify_l2_cosine_and_resnet_extractor"]()
            _CV17["ret"] = ns["run_retrieval_benchmark"](rng)
        for line in buf.getvalue().splitlines():
            if line.strip():
                assert line in out, line
        _CV17["classes"] = ns["RETRIEVAL_CLASSES"]
    return _CV17


@figure(G)
def cv17_ocr_fig() -> None:
    """The unevenly lit plate, the fixed threshold at 130 and the adaptive threshold with the boxes read."""
    from matplotlib.patches import Rectangle

    from . import BLUE, INK

    r = _cv17_run()["ocr"]
    fig, axes = new(3.6, 3.9, nrows=3, ncols=1)
    _thumb(axes[0], _rgb(r["plate_bgr"]))
    axes[0].set_title("ảnh: trái sáng, phải tối", fontsize=8.5, fontweight="normal", color=INK)
    _thumb(axes[1], np.stack([255 - r["global_bin"]] * 3, axis=-1))
    axes[1].set_title("ngưỡng cố định 130: mép phải tối thành chữ", fontsize=8.5, fontweight="normal", color=INK)
    _thumb(axes[2], np.stack([255 - r["clean_bin"]] * 3, axis=-1))
    for (x, y, w, h), ch in zip(r["bboxes"], r["recognized"]):
        axes[2].add_patch(Rectangle((x - 0.5, y - 0.5), w, h, fill=False, ec=BLUE, lw=1.3))
        axes[2].text(x + w / 2, y - 2, ch, ha="center", va="bottom", fontsize=8, color=BLUE, fontweight="bold")
    axes[2].set_ylim(71.5, -0.5)
    axes[2].set_title("ngưỡng thích nghi + đóng nét: 5 hộp, đọc AF429", fontsize=8.5, fontweight="normal", color=INK)
    fig.tight_layout(h_pad=0.7)
    save(fig, G, "cv-ocr-threshold", boxes=[list(b) for b in r["bboxes"]], recognized=r["recognized"])


@figure(G)
def cv17_vectors_fig() -> None:
    """q = (3, 4), a = (6, 8), b = (4, 3): Euclid picks b, cosine picks a."""
    from matplotlib.patches import Arc

    from . import BLUE, INK, MUTED, ORANGE

    v = _cv17_run()["vec"]
    q, a, b = v["q"], v["a"], v["b"]
    fig, ax = new(3.2, 3.0)
    ax.add_patch(Arc((0, 0), 2, 2, theta1=0, theta2=90, color=MUTED, lw=0.9, ls=(0, (3, 2))))
    for vec, name, color, ls in [(a, "a = (6, 8)", BLUE, "-"), (q, "q = (3, 4)", INK, "-"), (b, "b = (4, 3)", ORANGE, "-")]:
        ax.annotate("", xy=vec, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, ls=ls))
    ax.text(a[0] + 0.15, a[1], "a = (6, 8)", fontsize=8, color=BLUE, va="center")
    ax.text(q[0] - 0.25, q[1] + 0.2, "q = (3, 4)", fontsize=8, color=INK, ha="right", va="bottom")
    ax.text(b[0] + 0.2, b[1] - 0.2, "b = (4, 3)", fontsize=8, color=ORANGE, va="top")
    ax.plot([q[0], b[0]], [q[1], b[1]], color=ORANGE, lw=1.0, ls=(0, (2, 2)))
    ax.text((q[0] + b[0]) / 2 + 0.15, (q[1] + b[1]) / 2 + 0.15, "1,41", fontsize=7.5, color=ORANGE)
    ax.text(1.05, 0.15, "vòng độ dài 1", fontsize=7, color=MUTED)
    ax.set_xlim(0, 8.6)
    ax.set_ylim(0, 8.8)
    ax.set_aspect("equal")
    ax.set_xticks([0, 2, 4, 6, 8], ["0", "2", "4", "6", "8"], fontsize=7.5)
    ax.set_yticks([0, 2, 4, 6, 8], ["0", "2", "4", "6", "8"], fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Euclid: b gần q hơn (1,41 so với 5)\ncosine: a cùng hướng q (1 so với 0,96)", fontsize=8.5,
                 fontweight="normal", color=INK)
    fig.tight_layout()
    save(fig, G, "cv-embed-vectors", q=q.tolist(), a=a.tolist(), b=b.tolist())


@figure(G)
def cv17_retrieval_fig() -> None:
    """The first query whose five nearest raw-pixel neighbours include another class, against the embedding search."""
    from matplotlib.patches import Rectangle

    from . import BLUE, INK, ORANGE

    d = _cv17_run()
    r, classes = d["ret"], d["classes"]
    y_g, y_q = r["y_gal"], r["y_qry"]
    qi = next(i for i in range(len(y_q)) if (y_g[r["raw_idx"][i, :5]] != y_q[i]).any())
    rows = [("pixel + Euclid", r["raw_idx"][qi, :5]), ("embedding + cosine", r["cos_idx"][qi, :5])]
    fig, axes = new(4.3, 2.3, nrows=2, ncols=6)
    for row, (name, idx) in enumerate(rows):
        _thumb(axes[row, 0], _rgb(r["qry_bgr"][qi]))
        axes[row, 0].set_title(f"ảnh hỏi, rồi 5 ảnh gần nhất theo {name}", fontsize=8, fontweight="normal",
                               loc="left", color=INK)
        for k, gi in enumerate(idx, start=1):
            ax = axes[row, k]
            _thumb(ax, _rgb(r["gal_bgr"][gi]))
            ok = int(y_g[gi]) == int(y_q[qi])
            ax.add_patch(Rectangle((-0.5, -0.5), 32, 32, fill=False, ec=BLUE if ok else ORANGE, lw=2.2,
                                   ls="-" if ok else (0, (2, 1.5))))
    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    save(fig, G, "cv-embed-retrieval", query=int(qi), query_class=classes[int(y_q[qi])],
         raw_top5=[classes[int(y_g[i])] for i in r["raw_idx"][qi, :5]],
         emb_top5=[classes[int(y_g[i])] for i in r["cos_idx"][qi, :5]])


# ---------------------------------------------------------------- cv-16

_CV16: dict = {}


def _cv16_run() -> dict:
    if not _CV16:
        ns = example("computer-vision", "cv-16")
        out = recorded_stdout("cv-16")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ns["verify_hand_worked_examples"]()
            _CV16.update(ns["run_end_to_end_project"]())
        for line in buf.getvalue().splitlines():
            if line.strip():
                assert line in out, line
    return _CV16


@figure(G)
def cv16_errors_fig() -> None:
    """One test image the model gets right and the three with the lowest foreground mIoU: picture, truth, prediction."""
    from matplotlib.patches import Patch

    from . import BLUE, GREEN, INK, ORANGE

    r = _cv16_run()
    colors = [_BG_MASK, BLUE, ORANGE, GREEN]
    picks = [(r["best"][2], "đúng: tròn đỏ, hai tam giác lục"),
             (r["worst"][0], "vuông đỏ thành tròn, tròn lam thành vuông"),
             (r["worst"][1], "hai vuông đỏ chạm nhau thành tròn"),
             (r["worst"][2], "tam giác lục đè lên vuông thành vuông")]
    fig, axes = new(3.6, 5.0, nrows=len(picks), ncols=3)
    for row, (i, title) in enumerate(picks):
        _thumb(axes[row, 0], _rgb(r["x_te_bgr"][i]))
        _mask_ax(axes[row, 1], r["m_te"][i], colors)
        _mask_ax(axes[row, 2], r["test"]["pred_masks"][i], colors)
        axes[row, 0].set_title(f"ảnh {i}: {title}", fontsize=8, fontweight="normal", loc="left", color=INK)
    for col, name in enumerate(["ảnh", "mask thật", "dự đoán"]):
        axes[-1, col].set_xlabel(name, fontsize=8, color=INK)
    handles = [Patch(color=c, label=n) for c, n in zip(colors[1:], ["tròn", "vuông", "tam giác"])]
    fig.legend(handles=handles, loc="lower center", ncols=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(h_pad=0.2, w_pad=0.4, rect=(0, 0.04, 1, 1))
    save(fig, G, "cv-proj-errors", test_images=[i for i, _ in picks],
         note="Windows run; the Linux CI run lists the same three worst test images")


@figure(G)
def cv16_shortcut_fig() -> None:
    """Share of each class's pixels predicted correctly, split by whether the shape wears its class colour."""
    from . import BLUE, INK, ORANGE

    r = _cv16_run()
    own = [v * 100 for v in r["own_acc"]]
    other = [v * 100 for v in r["other_acc"]]
    x = np.arange(3)
    w = 0.38
    fig, ax = new(3.6, 2.6)
    ax.bar(x - w / 2, own, w, color=BLUE, label="màu quen của lớp")
    ax.bar(x + w / 2, other, w, color="white", ec=ORANGE, hatch="///", lw=1.2, label="màu khác")
    for xi, a, b in zip(x, own, other):
        ax.text(xi - w / 2, a + 1.5, f"{a:.0f}%", ha="center", va="bottom", fontsize=7.5, color=BLUE)
        ax.text(xi + w / 2, b + 1.5, f"{b:.0f}%", ha="center", va="bottom", fontsize=7.5, color=ORANGE)
    ax.set_xticks(x, ["tròn (đỏ)", "vuông (lam)", "tam giác (lục)"], fontsize=8)
    ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"], fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("pixel vật đoán đúng lớp", fontsize=8.5, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncols=2)
    fig.tight_layout()
    save(fig, G, "cv-proj-shortcut", own_acc=[round(v, 4) for v in r["own_acc"]],
         other_acc=[round(v, 4) for v in r["other_acc"]], note="Windows run")


@figure(G)
def cv16_curve_fig() -> None:
    """Validation foreground mIoU per epoch, with a filled marker at each epoch that wrote a new checkpoint."""
    from . import BLUE, INK, MUTED

    r = _cv16_run()
    hist = r["history"]
    ep = np.arange(1, len(hist) + 1)
    saved, best = [], -1.0
    for e, v in zip(ep, hist):
        if v > best:
            best = v
            saved.append(int(e))
    fig, ax = new(3.6, 2.5)
    ax.plot(ep, hist, color=BLUE, lw=1.5)
    ax.plot(ep, hist, ls="none", marker="o", ms=5, mfc="white", mec=BLUE, mew=1.2, label="không lưu")
    ax.plot(saved, [hist[e - 1] for e in saved], ls="none", marker="o", ms=5, color=BLUE, label="lưu checkpoint")
    kept = saved[-1]
    ax.annotate(f"giữ epoch {kept}", xy=(kept, hist[kept - 1]), xytext=(kept - 4.5, hist[kept - 1] + 0.06),
                fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xticks([1, 5, 10, 15], ["1", "5", "10", "15"], fontsize=8)
    ax.set_yticks([0.3, 0.5, 0.7], ["0,3", "0,5", "0,7"], fontsize=8)
    ax.set_ylim(0.3, 0.82)
    ax.set_xlabel("epoch", fontsize=8.5, color=INK)
    ax.set_ylabel("val fg_mIoU", fontsize=8.5, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#ebe8e1", lw=0.8)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, G, "cv-proj-curve", history=[round(v, 4) for v in hist], saved=saved,
         note="Windows run; the Linux CI run keeps epoch 13")


# ---------------------------------------------------------------- cv-02


@figure(G)
def cv02_hsv_fig() -> None:
    """Two oranges under light and in shade: the picture, its V and H channels, and the RGB and HSV threshold masks."""
    from . import INK

    r = run_checked("cv-02", "demo_color_spaces")
    hsv = r["scene_hsv"]
    panels = [
        ("ảnh: cam dưới đèn, cam trong bóng râm", r["scene_rgb"], None),
        ("kênh V (độ sáng): hai vật khác hẳn", hsv[..., 2], 255),
        ("kênh H (sắc độ): hai vật như nhau", hsv[..., 0], 179),
        ("ngưỡng RGB: bắt 1 trong 2 vật", r["rgb_mask"].astype(np.uint8) * 255, 255),
        ("ngưỡng HSV: bắt cả 2 vật", r["hsv_mask"].astype(np.uint8) * 255, 255),
    ]
    fig, axes = new(3.4, 5.8, nrows=len(panels), ncols=1)
    for ax, (title, img, vmax) in zip(axes, panels):
        if vmax is None:
            ax.imshow(img, interpolation="nearest")
        else:
            ax.imshow(img, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=8.5, fontweight="normal", color=INK)
    fig.tight_layout(h_pad=0.8)
    save(fig, G, "cv-hsv-masks", light=r["scene_hsv"][10, 10].tolist(), shade=r["scene_hsv"][10, 42].tolist(),
         note="H shown on 0 to 179, V and masks on 0 to 255")


@figure(G)
def cv02_interp_fig() -> None:
    """Absolute error after rotating a smooth pattern by 30 degrees and back, centre 32x32, for three interpolations."""
    from . import INK

    run_checked("cv-02", "demo_color_spaces")
    r = run_checked("cv-02", "demo_affine_and_interpolation")
    inner = slice(16, 48)
    errs = {k: np.abs(r["pattern"][inner, inner] - v[inner, inner]) for k, v in r["back"].items()}
    vmax = 4.0
    names = {"INTER_NEAREST": "NEAREST", "INTER_LINEAR": "LINEAR", "INTER_CUBIC": "CUBIC"}
    fig, axes = new(3.2, 3.5, nrows=2, ncols=2)
    axes = axes.ravel()
    axes[0].imshow(r["pattern"][inner, inner], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    axes[0].set_title("ảnh gốc, vùng tâm", fontsize=8.5, fontweight="normal", color=INK)
    for sp in axes[0].spines.values():
        sp.set_visible(False)
    for ax, (k, e) in zip(axes[1:], errs.items()):
        ax.imshow(e, cmap="Greys", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{names[k]}: MAE {_comma(float(e.mean()), 2)}", fontsize=8.5, fontweight="normal", color=INK)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#d8d4cc")
    fig.tight_layout(w_pad=0.8, h_pad=0.6)
    save(fig, G, "cv-interp-error", mae={k: round(float(e.mean()), 4) for k, e in errs.items()},
         max_err={k: round(float(e.max()), 2) for k, e in errs.items()},
         vmax=vmax, note="white is 0, black is 4 grey levels or more; same scale in the three panels")


# ---------------------------------------------------------------- cv-03


@figure(G)
def cv03_denoise_fig() -> None:
    """Gaussian and salt-and-pepper noise on the synthetic scene, then Gaussian, median and bilateral filtering."""
    from . import INK

    run_checked("cv-03", "verify_5x5_and_tensor_conventions")
    run_checked("cv-03", "benchmark_separable_gaussian")
    r = run_checked("cv-03", "compare_denoisers_and_sharpening")
    clean = r["clean"]
    cols = list(r["results"].keys())
    rows = ["nhiễu", "Gaussian 5x5", "Median 3x3", "Bilateral d=5"]

    def psnr(img: np.ndarray) -> float:
        mse = float(np.mean((clean.astype(np.float64) - img.astype(np.float64)) ** 2))
        return 10.0 * np.log10(255.0 ** 2 / mse)

    fig, axes = new(3.4, 7.0, nrows=len(rows), ncols=2)
    col_names = ["nhiễu Gaussian", "nhiễu muối tiêu"]
    for c, key in enumerate(cols):
        for rr, name in enumerate(rows):
            ax = axes[rr, c]
            img = r["results"][key][name]
            _thumb(ax, _rgb(img))
            label = col_names[c] if name == "nhiễu" else name
            ax.set_title(f"{label}\nPSNR {_comma(psnr(img), 2)} dB", fontsize=8, fontweight="normal", color=INK)
    fig.tight_layout(h_pad=0.5, w_pad=0.6)
    save(fig, G, "cv-denoise", psnr={k: {n: round(psnr(v), 2) for n, v in r["results"][k].items()} for k in cols})


# ---------------------------------------------------------------- cv-04


def _gray_ax(ax, img: np.ndarray, vmax: float = 255.0) -> None:
    ax.imshow(img, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


@figure(G)
def cv04_canny_steps_fig() -> None:
    """The noisy scene, the gradient magnitude, what NMS keeps above the low threshold and the final Canny edges."""
    from . import INK

    r = run_checked("cv-04", "demo_canny_comparison")
    nms_low = r["nms"] >= 40.0
    edges = r["edges"] > 0
    n_mag = int(np.sum(r["mag"] >= 40.0))
    fig, axes = new(3.6, 4.5, nrows=2, ncols=2)
    _gray_ax(axes[0, 0], r["noisy"])
    axes[0, 0].set_title("1. ảnh có nhiễu", fontsize=8.5, fontweight="normal", color=INK)
    _gray_ax(axes[0, 1], r["mag"], vmax=float(np.percentile(r["mag"], 99.5)))
    axes[0, 1].set_title(f"2. độ lớn gradient\n{n_mag} px có |G| ≥ 40", fontsize=8.5, fontweight="normal", color=INK)
    _gray_ax(axes[1, 0], 255 - 255 * nms_low.astype(np.uint8))
    axes[1, 0].set_title(f"3. sau NMS\n{int(nms_low.sum())} px còn |G| ≥ 40", fontsize=8.5, fontweight="normal", color=INK)
    _gray_ax(axes[1, 1], 255 - 255 * edges.astype(np.uint8))
    axes[1, 1].set_title(f"4. ngưỡng kép 40/150\n{int(edges.sum())} px biên", fontsize=8.5, fontweight="normal", color=INK)
    for ax in (axes[1, 0], axes[1, 1]):
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#d6d2ca")
    fig.tight_layout(h_pad=1.4, w_pad=0.8)
    save(fig, G, "cv-canny-steps", mag_ge_40=n_mag, nms_ge_40=int(nms_low.sum()), edges=int(edges.sum()))


@figure(G)
def cv04_thresholds_fig() -> None:
    """One threshold at 150, one at 40 and the double threshold, each in its own square image for a three-column block."""
    from . import BLUE, ORANGE

    import cv2

    r = run_checked("cv-04", "demo_canny_comparison")
    ns = example("computer-vision", "cv-04")
    true_edges = ns["canny_numpy"](r["clean"], 40.0, 150.0, 1.0)[2] > 0
    kernel = np.ones((3, 3), np.uint8)
    near_true = cv2.dilate(true_edges.astype(np.uint8), kernel) > 0
    files = {"chỉ 150": "cv-canny-thr-150", "chỉ 40": "cv-canny-thr-40", "kép 40/150": "cv-canny-thr-double"}
    for key, m in r["variants"].items():
        near_m = cv2.dilate(m.astype(np.uint8), kernel) > 0
        extra = m & ~near_true
        missed = true_edges & ~near_m
        rgb = np.full(m.shape + (3,), 255, dtype=np.uint8)
        rgb[m] = (28, 27, 25)
        rgb[extra] = tuple(int(ORANGE[i : i + 2], 16) for i in (1, 3, 5))
        rgb[missed] = tuple(int(BLUE[i : i + 2], 16) for i in (1, 3, 5))
        fig, ax = new(2.2, 2.2)
        _thumb(ax, rgb)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#d6d2ca")
        fig.tight_layout(pad=0.2)
        save(fig, G, files[key], px=int(m.sum()), extra=int(extra.sum()), missed=int(missed.sum()),
             true_edges=int(true_edges.sum()))


# ---------------------------------------------------------------- cv-05


def _cv05_run() -> dict:
    """The thresholds and the cleaned masks of the cv-05 example, every printed line checked."""
    ns = example("computer-vision", "cv-05")
    rng = ns["set_seed"](ns["SEED"])
    bgr, gt = ns["make_synthetic_uneven_lighting_bgr"](rng, size=128)
    r = run_checked("cv-05", "verify_otsu_demo", bgr, gt)
    run_checked("cv-05", "verify_morphology_5x5")
    variants = run_checked("cv-05", "run_cleanup_and_tensor_bridge", bgr, r["mask_adapt"], gt)
    iou = {k: ns["compute_iou_and_dice"](m, gt)[0] for k, m in variants.items()}
    return {**r, "variants": variants, "iou": iou, "ns": ns}


@figure(G)
def cv05_masks_fig() -> None:
    """The unevenly lit picture, the true mask and the masks from a fixed threshold, Otsu, the adaptive threshold and cleaning."""
    from . import INK

    r = _cv05_run()
    ns = r["ns"]
    gt = r["gt"]

    def iou(m: np.ndarray) -> str:
        return _comma(ns["compute_iou_and_dice"](m, gt)[0], 3)

    t = int(r["t_otsu"])
    panels = [
        (r["gray"], "ảnh xám"),
        (gt, "mặt nạ đúng"),
        (r["mask_global"], f"ngưỡng 127\nIoU {iou(r['mask_global'])}"),
        (r["mask_otsu"], f"Otsu, t = {t}\nIoU {iou(r['mask_otsu'])}"),
        (r["mask_adapt"], f"thích nghi 45x45\nIoU {iou(r['mask_adapt'])}"),
        (r["variants"]["đóng rồi mở"], f"đóng rồi mở\nIoU {iou(r['variants']['đóng rồi mở'])}"),
    ]
    fig, axes = new(3.6, 5.6, nrows=3, ncols=2)
    for ax, (img, title) in zip(axes.ravel(), panels):
        _gray_ax(ax, img)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#d6d2ca")
        ax.set_title(title, fontsize=8.5, fontweight="normal", color=INK)
    fig.tight_layout(h_pad=0.8, w_pad=0.8)
    save(fig, G, "cv-thresh-masks", t_otsu=t, iou={k: round(v, 4) for k, v in r["iou"].items()})


@figure(G)
def cv05_hist_fig() -> None:
    """Grey levels of background and object pixels overlap, so no single threshold separates them."""
    from . import BLUE, INK, MUTED, ORANGE

    r = _cv05_run()
    g, fg = r["gray"], r["gt"] > 0
    bins = np.arange(0, 257, 4)
    hb, _ = np.histogram(g[~fg], bins=bins)
    ho, _ = np.histogram(g[fg], bins=bins)
    t = int(r["t_otsu"])
    fig, ax = new(4.2, 2.8)
    ax.stairs(hb, bins, color=BLUE, lw=1.6, label=f"nền ({int((~fg).sum())} px)")
    ax.stairs(ho, bins, color=ORANGE, lw=1.6, ls=(0, (4, 1.5)), label=f"vật ({int(fg.sum())} px)")
    for x, name in ((t, f"Otsu {t}"), (127, "127")):
        ax.axvline(x, color=MUTED, lw=1.0, ls=":")
    ymax = float(max(hb.max(), ho.max()))
    ax.set_ylim(0, ymax * 1.2)
    ax.text(t - 3, ymax * 1.18, f"Otsu {t}", ha="right", va="top", fontsize=8, color=INK)
    ax.text(127 + 3, ymax * 1.18, "127", ha="left", va="top", fontsize=8, color=INK)
    ax.set_xlim(0, 256)
    ax.set_xlabel("mức xám")
    ax.set_ylabel("số pixel")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, G, "cv-thresh-hist", t_otsu=t, background=int((~fg).sum()), object=int(fg.sum()))


@figure(G)
def cv05_order_fig() -> None:
    """The adaptive mask near the L-shaped object, then opening before closing and closing before opening."""
    from . import INK

    r = _cv05_run()
    v = r["variants"]
    crop = (slice(64, 112), slice(66, 114))
    panels = [("thô", "thô"), ("mở rồi đóng", "mở rồi đóng"), ("đóng rồi mở", "đóng rồi mở")]
    fig, axes = new(3.6, 1.65, nrows=1, ncols=3)
    for ax, (key, title) in zip(axes, panels):
        _gray_ax(ax, v[key][crop])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#d6d2ca")
        ax.set_title(title, fontsize=8.5, fontweight="normal", color=INK)
    fig.tight_layout(w_pad=0.6)
    save(fig, G, "cv-morph-order", crop_rows=[64, 112], crop_cols=[66, 114])


# ---------------------------------------------------------------- cv-06


def _cv06_run() -> dict:
    """Scene, Harris map, matches at 25 degrees and the invariance counts of the cv-06 example, every printed line checked."""
    ns = example("computer-vision", "cv-06")
    bgr = ns["create_textured_scene"](size=160)
    gray = run_checked("cv-06", "inspect_image_and_tensor_conventions", bgr)
    harris = run_checked("cv-06", "run_harris_verification", gray)
    match = run_checked("cv-06", "run_matching_comparison", bgr, gray)
    run_checked("cv-06", "run_invariance_benchmark", bgr, gray)
    return {"bgr": bgr, "gray": gray, **harris, **match}


@figure(G)
def cv06_matches_fig() -> None:
    """Matches after Lowe's ratio test between the scene and the same scene rotated 25 degrees and shrunk to 0.9."""
    from matplotlib.lines import Line2D

    from . import BLUE, INK, ORANGE

    r = _cv06_run()
    a, b = _rgb(r["bgr"]), _rgb(r["target"])
    gap = 10
    canvas = np.full((a.shape[0], a.shape[1] * 2 + gap, 3), 255, dtype=np.uint8)
    canvas[:, : a.shape[1]] = a
    canvas[:, a.shape[1] + gap :] = b
    off = a.shape[1] + gap
    fig, axes = new(3.6, 4.1, nrows=2, ncols=1)
    for ax, key in zip(axes, ("sift", "orb")):
        res = r["results"][key]
        _thumb(ax, canvas)
        for pa, pb, ok in sorted(res["pairs"], key=lambda t: t[2]):
            color = BLUE if ok else ORANGE
            ax.plot([pa[0], pb[0] + off], [pa[1], pb[1]], color=color, lw=0.5, alpha=0.85)
            ax.plot([pa[0], pb[0] + off], [pa[1], pb[1]], ls="none", marker="o" if ok else "s", ms=1.6,
                    color=color)
        n_ok = int(res["inliers"])
        n = int(res["good_matches"])
        ax.set_title(f"{res['method']}: {n} cặp qua Lowe, {n_ok} cặp đúng", fontsize=8.5, fontweight="normal",
                     color=INK)
    handles = [Line2D([], [], color=BLUE, marker="o", ms=4, lw=1, label="đúng: lệch tối đa 3 px"),
               Line2D([], [], color=ORANGE, marker="s", ms=4, lw=1, label="sai")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.8)
    save(fig, G, "cv-feature-matches", **{k: {"good": int(v["good_matches"]), "correct": int(v["inliers"])}
                                          for k, v in r["results"].items()})


@figure(G)
def cv06_harris_fig() -> None:
    """The Harris response of the scene and the local peaks above 2% of its maximum."""
    from . import BLUE, INK

    r = _cv06_run()
    h = r["harris"]
    fig, axes = new(3.6, 2.0, nrows=1, ncols=2)
    _thumb(axes[0], _rgb(r["bgr"]))
    axes[0].set_title("ảnh 160x160", fontsize=8.5, fontweight="normal", color=INK)
    _gray_ax(axes[1], 150 + 0.4 * r["gray"].astype(np.float64))
    ys, xs = np.nonzero(r["corners"])
    axes[1].plot(xs, ys, ls="none", marker="o", ms=2.2, mfc="none", mec=BLUE, mew=0.8)
    for sp in axes[1].spines.values():
        sp.set_visible(True)
        sp.set_color("#d6d2ca")
    axes[1].set_title(f"{len(xs)} đỉnh của R", fontsize=8.5, fontweight="normal", color=INK)
    fig.tight_layout(w_pad=0.8)
    save(fig, G, "cv-harris-map", peaks=int(len(xs)))


@figure(G)
def cv06_lowe_fig() -> None:
    """Pairs kept and the share of correct ones as Lowe's ratio threshold moves, for SIFT and ORB."""
    from . import BLUE, ORANGE

    r = _cv06_run()
    rhos = np.round(np.arange(0.40, 1.0001, 0.05), 2)
    fig, axes = new(3.6, 4.2, nrows=2, ncols=1, sharex=True)
    meta = {}
    for key, color, marker, name in (("sift", BLUE, "o", "SIFT"), ("orb", ORANGE, "s", "ORB")):
        knn = r["results"][key]["knn"]
        kept, share = [], []
        for rho in rhos:
            oks = [ok for d1, d2, ok in knn if d1 < rho * d2]
            kept.append(sum(oks))
            share.append(100.0 * sum(oks) / len(oks) if oks else np.nan)
        axes[0].plot(rhos, kept, color=color, marker=marker, ms=3.5, lw=1.3, label=name)
        axes[1].plot(rhos, share, color=color, marker=marker, ms=3.5, lw=1.3, label=name)
        meta[key] = {"rho": rhos.tolist(), "correct": kept, "share": [round(v, 1) for v in share]}
    for ax in axes:
        ax.axvline(0.75, color="#9a958c", lw=0.9, ls=":")
    axes[0].set_ylabel("số cặp đúng")
    axes[1].set_ylabel("tỷ lệ cặp đúng (%)")
    axes[1].set_xlabel("ngưỡng Lowe ρ")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(h_pad=0.8)
    save(fig, G, "cv-lowe-ratio", **meta)


# ---------------------------------------------------------------- cv-07


def _cv07_run() -> dict:
    """Hand example, RANSAC experiment and rectification of the cv-07 example, every printed line checked."""
    hand = run_checked("cv-07", "verify_hand_worked_example")
    ransac = run_checked("cv-07", "run_ransac_experiment")
    rect = run_checked("cv-07", "run_rectification_and_tensor_demo")
    return {"hand": hand, "ransac": ransac, "rect": rect, "ns": example("computer-vision", "cv-07")}


@figure(G)
def cv07_rectify_fig() -> None:
    """A flat page photographed at an angle, its four corners, and the page warped back flat."""
    from . import BLUE, INK

    r = _cv07_run()["rect"]
    fig, ax0 = new(3.6, 3.9)
    ax0.remove()
    plt_axes = fig.subplots(2, 2, gridspec_kw={"height_ratios": [1.25, 1]})
    for ax in plt_axes.ravel():
        ax.remove()
    gs = plt_axes[0, 0].get_gridspec()
    top = fig.add_subplot(gs[0, :])
    left = fig.add_subplot(gs[1, 0])
    right = fig.add_subplot(gs[1, 1])
    _thumb(top, _rgb(r["camera"]))
    c = r["corners"]
    top.plot(np.append(c[:, 0], c[0, 0]), np.append(c[:, 1], c[0, 1]), color=BLUE, lw=1.0, ls=":")
    top.plot(c[:, 0], c[:, 1], ls="none", marker="o", ms=4, mfc="white", mec=BLUE, mew=1.2)
    top.set_title("ảnh chụp nghiêng 160x120, bốn góc trang", fontsize=8.5, fontweight="normal", color=INK)
    _thumb(left, _rgb(r["flat"]))
    left.set_title("trang gốc 100x80", fontsize=8.5, fontweight="normal", color=INK)
    _thumb(right, _rgb(r["rect"]))
    right.set_title("sau chỉnh phẳng", fontsize=8.5, fontweight="normal", color=INK)
    for ax in (left, right):
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#d6d2ca")
    fig.tight_layout(h_pad=0.8, w_pad=0.8)
    save(fig, G, "cv-homography-rectify", corners=r["corners"].astype(int).tolist())


@figure(G)
def cv07_square_fig() -> None:
    """A 4x4 grid on the square and its image under H: the centre goes to the diagonals' crossing, not the midpoint."""
    from . import BLUE, INK, MUTED, ORANGE

    run = _cv07_run()
    h, ns = run["hand"], run["ns"]
    H = h["H"]
    fig, axes = new(3.6, 2.2, nrows=1, ncols=2)
    t = np.linspace(0.0, 4.0, 41)
    for ax, mapped, title in ((axes[0], False, "hình vuông nguồn"), (axes[1], True, "ảnh qua H")):
        for k in range(5):
            for line in (np.column_stack([t, np.full_like(t, k)]), np.column_stack([np.full_like(t, k), t])):
                pts = ns["apply_homography"](H, line) if mapped else line
                ax.plot(pts[:, 0], pts[:, 1], color=MUTED, lw=0.6)
        for d in (np.column_stack([t, t]), np.column_stack([t, 4.0 - t])):
            pts = ns["apply_homography"](H, d) if mapped else d
            ax.plot(pts[:, 0], pts[:, 1], color=BLUE, lw=0.9, ls=":")
        centre = ns["apply_homography"](H, np.array([[2.0, 2.0]]))[0] if mapped else np.array([2.0, 2.0])
        ax.plot(*centre, ls="none", marker="o", ms=5, color=BLUE)
        label = f"({_comma(centre[0], 2)}; {_comma(centre[1], 2)})"
        ax.annotate(label, centre, xytext=(5, -4), textcoords="offset points", fontsize=7.5, color=INK, va="top")
        if mapped:
            ax.plot(2.0, 2.0, ls="none", marker="s", ms=4.5, color=ORANGE)
            ax.annotate("(2; 2)", (2.0, 2.0), xytext=(-6, 0), textcoords="offset points", fontsize=7.5, color=ORANGE,
                        ha="right", va="center")
        ax.set_xlim(-0.4, 4.4)
        ax.set_ylim(4.4, -0.4)
        ax.set_aspect("equal")
        ax.set_xticks([0, 2, 4])
        ax.set_yticks([0, 2, 4])
        ax.set_title(title, fontsize=8.5, fontweight="normal", color=INK)
    fig.tight_layout(w_pad=1.0)
    save(fig, G, "cv-homography-square", centre=[2.0, round(float(ns["apply_homography"](H, np.array([[2.0, 2.0]]))[0][1]), 4)])


@figure(G)
def cv07_ransac_fig() -> None:
    """Reprojection error of each of the 16 correct pairs under H from plain DLT on all 24 pairs and under H from RANSAC."""
    from . import BLUE, INK, ORANGE

    run = _cv07_run()
    r, ns = run["ransac"], run["ns"]
    n = int(r["n_inliers"])
    src, dst = r["src"][:n], r["dst"][:n]
    rows = (("H_naive", "DLT 24 cặp", ORANGE, "s"), ("H_ransac", "RANSAC", BLUE, "o"))
    fig, ax = new(3.6, 1.7)
    meta = {}
    for y, (key, name, color, marker) in enumerate(rows):
        err = np.linalg.norm(ns["apply_homography"](r[key], src) - dst, axis=1)
        meta[key] = {"rmse": round(float(np.sqrt(np.mean(err**2))), 4), "errors": np.round(err, 2).tolist()}
        ax.plot(err, np.full_like(err, 1 - y), ls="none", marker=marker, ms=4.5, color=color, alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 1000)
    ax.set_xticks([0.1, 1, 10, 100, 1000])
    ax.set_xticklabels(["0,1", "1", "10", "100", "1000"])
    ax.set_yticks([1, 0])
    ax.set_yticklabels([name for _, name, _, _ in rows])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("sai số tái chiếu (px, thang log)")
    ax.tick_params(axis="y", length=0)
    for lab, (_, _, color, _) in zip(ax.get_yticklabels(), rows):
        lab.set_color(color)
    fig.tight_layout()
    save(fig, G, "cv-homography-ransac", **meta)
