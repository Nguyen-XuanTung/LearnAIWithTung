"""Targeted regression tests for fixed educational solution modules across all 5 courses."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent.parent


def _load_module(rel_path: str):
    path = ROOT / rel_path
    mod_name = path.stem.replace("-", "_")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_fnd03_drops_missing_target_without_imputing_y() -> None:
    mod = _load_module("solutions/foundations/fnd-03_solution.py")
    listings = pd.DataFrame(
        {
            "listing_id": ["L1", "L2", "L3"],
            "district": ["D1", "D1", "D2"],
            "area_m2": [50.0, 60.0, np.nan],
            "rooms": [2, 2, 3],
            "price_billion": [4.0, np.nan, 6.0],
        }
    )
    districts = pd.DataFrame({"district": ["D1", "D2"], "center_distance_km": [1.0, 4.0]})
    merged, X, y = mod.prepare_housing_features(listings, districts)
    assert len(merged) == 2
    assert X.shape == (2, 4)
    assert y.tolist() == [4.0, 6.0]


def test_fnd06_bayes_rejects_nan_inputs() -> None:
    mod = _load_module("solutions/foundations/fnd-06_solution.py")
    with pytest.raises(ValueError):
        mod.bayes_multi_class_posterior(np.array([0.5, 0.5]), np.array([np.nan, 0.4]))


def test_fnd08_handles_identical_column_names() -> None:
    mod = _load_module("solutions/foundations/fnd-08_solution.py")
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 20.0]})
    res = mod.eda_numeric_summary(df, "x", "x", bins=3)
    assert res["n_valid"] == 5
    assert res["pearson_r"] == pytest.approx(1.0, abs=1e-4)


def test_ml08_and_ml11_input_validation_regressions() -> None:
    nb_mod = _load_module("solutions/machine-learning/ml-08_solution.py")
    with pytest.raises(ValueError):
        nb_mod.fit_multinomial_nb(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0, 1]), alpha=0.0)

    rf_mod = _load_module("solutions/machine-learning/ml-11_solution.py")
    X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]])
    with pytest.raises(ValueError):
        rf_mod.fit_bagging_rf_oob(X, np.array([0.0, 0.5, 1.0]), X, n_estimators=5)
    with pytest.raises(ValueError):
        rf_mod.fit_bagging_rf_oob(X, np.array([0, 1, 1]), X, max_features=True)  # type: ignore[arg-type]


def test_dl11_dl12_dl14_input_validation_regressions() -> None:
    dl11 = _load_module("solutions/deep-learning/dl-11_solution.py")
    with pytest.raises(ValueError):
        dl11.compute_init_std(True, 64, mode="he")  # type: ignore[arg-type]

    dl12 = _load_module("solutions/deep-learning/dl-12_solution.py")
    with pytest.raises(ValueError):
        dl12.inverted_dropout_step(
            np.ones((2, 2)),
            np.ones((2, 2)),
            p=0.5,
            mask=np.ones((2, 3)),
            training=False,
        )

    dl14 = _load_module("solutions/deep-learning/dl-14_solution.py")
    with pytest.raises(ValueError):
        dl14.conv2d_nchw(np.zeros((1, 1, 2, 2)), np.ones((1, 1, 3, 3)))


def test_cv02_black_image_zero_warnings_and_cv07_collinear_rejection() -> None:
    cv02 = _load_module("solutions/computer-vision/cv-02_solution.py")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        hsv = cv02.rgb_to_hsv_uint8(np.zeros((4, 4, 3), dtype=np.uint8))
        assert hsv.shape == (4, 4, 3)
        assert not caught

    cv07 = _load_module("solutions/computer-vision/cv-07_solution.py")
    collinear = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        cv07.compute_homography_dlt(collinear, collinear)


def test_cv10_cv11_cv12_cv14_regressions() -> None:
    cv10 = _load_module("solutions/computer-vision/cv-10_solution.py")

    class _AffineFalseNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4, affine=False))
            self.head = nn.Linear(4, 2)

    net = _AffineFalseNet()
    rep = cv10.configure_transfer_model(net, unfreeze_prefixes=(), head_prefix="head")
    assert rep["frozen_bn_eval_count"] == 1
    assert not net.stem[1].training

    cv11 = _load_module("solutions/computer-vision/cv-11_solution.py")
    with pytest.raises(ValueError):
        cv11.cutmix_and_soft_ce(
            np.zeros((3, 8, 8)),
            np.array([1.0, 0.0]),
            np.zeros((3, 8, 8)),
            np.array([0.0, 1.0]),
            (-1, -1, -2, -2),
            np.zeros(2),
        )

    cv12 = _load_module("solutions/computer-vision/cv-12_solution.py")
    preds = [{"boxes": np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float64), "scores": np.array([0.9, 0.8]), "labels": np.array([0, 0])}]
    gts = [{"boxes": np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float64), "labels": np.array([0, 0])}]
    res = cv12.evaluate_map_single_threshold(preds, gts, num_classes=1, iou_threshold=0.5)
    # Second prediction cannot double-match first GT (IoU with GT[1] is 81/119 ~ 0.68 >= 0.5, wait use disjoint GT[1]!)
    assert res["ap_per_class"][0] == 1.0
    gts_disjoint = [{"boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float64), "labels": np.array([0, 0])}]
    res2 = cv12.evaluate_map_single_threshold(preds, gts_disjoint, num_classes=1, iou_threshold=0.5)
    assert res2["ap_per_class"][0] == pytest.approx(0.5, abs=1e-4)

    cv14 = _load_module("solutions/computer-vision/cv-14_solution.py")
    seg = cv14.compute_segmentation_metrics(np.zeros((3, 3)), np.zeros((3, 3)), threshold=0.5, eps=0.0)
    assert seg["soft_dice"] == 1.0


def test_nlp12_dynamic_max_ngram_segments_five_syllable_compound() -> None:
    nlp12 = _load_module("solutions/natural-language-processing/nlp-12_solution.py")
    tokens = nlp12.normalize_and_segment(
        "Học máy và Xử Lý Ngôn Ngữ Tự Nhiên cho sinh viên",
        {"học máy", "xử lý ngôn ngữ tự nhiên"},
    )
    assert "xử_lý_ngôn_ngữ_tự_nhiên" in tokens
    assert "học_máy" in tokens
