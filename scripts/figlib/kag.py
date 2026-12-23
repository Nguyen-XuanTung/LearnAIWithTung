"""Figures for the Kaggle track (kaggle-applied: kag-01..03, ml-26). Numbers come from each lesson's verified example,
loaded with example(), and are checked against the recorded stdout where the lesson prints them."""

from __future__ import annotations

import numpy as np

from . import BLUE, INK, ORANGE, example, figure, new, save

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
    assert "AUC=0.9776" in out and "AUC=0.8450" in out
    fig, ax = new(3.6, 2.4)
    x = np.arange(1, 6)
    ax.bar(x - 0.18, [v * 100 for v in shares["StratifiedKFold"]], width=0.36, color=ORANGE, label="StratifiedKFold, AUC 0,98")
    ax.bar(x + 0.18, [v * 100 for v in shares["GroupKFold"]], width=0.36, color=BLUE, label="GroupKFold, AUC 0,85")
    ax.set_xticks(x, [f"fold {i}" for i in x], fontsize=9.5)
    for xi in x:
        ax.text(xi + 0.18, 2, "0%", ha="center", va="bottom", fontsize=8.5, color=BLUE)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("dòng kiểm định có\nbản sao trong train", fontsize=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=9)
    save(fig, G, "kag-group-leak", share_seen={k: [round(v, 4) for v in vs] for k, vs in shares.items()})
