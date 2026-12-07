"""Targeted regression tests for fixed educational solution modules and Applied AI Hubs."""

from __future__ import annotations

import importlib.util
import json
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


def test_fnd03_pandas_cleaning_and_parquet_roundtrip() -> None:
    mod = _load_module("solutions/python-practical/fnd-03_solution.py")
    df_house = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    clean = mod.fixed_pandas_cleaning(df_house)
    assert clean["null_condition_after"] == 0
    assert clean["first3_len"] == 3
    assert clean["parquet_same_shape"] is True

    top3 = mod.top3_districts_by_ppm2(df_house)
    assert len(top3) == 3


def test_fnd06_bayes_rejects_nan_inputs() -> None:
    mod = _load_module("solutions/data-science/fnd-06_solution.py")
    with pytest.raises(ValueError):
        mod.bayes_multi_class_posterior(np.array([0.5, 0.5]), np.array([np.nan, 0.4]))


def test_fnd08_eda_reports_clean_summary() -> None:
    mod = _load_module("solutions/data-science/fnd-08_solution.py")
    df_house = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    house_res = mod.summarize_col_eda(df_house, "area_m2")
    assert house_res["corr_with_price"] > 0.7
    churn_res = mod.eda_churn_report(df_churn)
    assert 0.0 < churn_res["churn_rate"] < 1.0


def test_ml03_regression_solutions_run_cleanly_on_housing_dataset() -> None:
    ml03 = _load_module("solutions/ml-fundamentals/ml-03_solution.py")
    analysis = ml03.analyze_housing_pipeline()
    assert analysis["has_data_leakage"] is False
    assert analysis["imputer_fit_scope"] == "train_only"

    df_house = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    fixed = ml03.fixed_housing_regressor(df_house, {"area_m2": 80.0, "distance_km": 4.0})
    assert fixed["test_rmse"] > 0.0
    assert fixed["single_pred"] > 0.0

    modified = ml03.run_feature_modified_regression(df_house)
    assert modified["test_r2"] > 0.85


def test_ml08_and_ml11_pipeline_solutions_run_cleanly() -> None:
    nb_mod = _load_module("solutions/ml-fundamentals/ml-08_solution.py")
    df_rev = pd.read_csv(ROOT / "datasets" / "product_reviews_vi.csv")
    nb_res = nb_mod.evaluate_text_nb(df_rev)
    assert nb_res["test_acc"] > 0.5
    assert 0.0 <= nb_res["test_roc_auc"] <= 1.0

    rf_mod = _load_module("solutions/ml-fundamentals/ml-11_solution.py")
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    rf_res = rf_mod.evaluate_rf_with_oob(df_churn)
    assert rf_res["oob_acc"] > 0.65
    assert rf_res["test_roc_auc"] > 0.7


def test_dl11_dl12_dl14_pytorch_solutions_regressions() -> None:
    dl11 = _load_module("solutions/deep-learning/dl-11_solution.py")
    with pytest.raises(ValueError):
        dl11.compute_init_std(True, 64, mode="he")  # type: ignore[arg-type]

    dl12 = _load_module("solutions/deep-learning/dl-12_solution.py")
    out = dl12.fixed_bn_dropout_inference(torch.randn(8, 6), torch.randn(1, 6))
    assert out["single_out_shape"] == (1, 2)
    assert out["deterministic_diff"] == pytest.approx(0.0, abs=1e-7)
    assert out["requires_grad"] is False

    dl14 = _load_module("solutions/deep-learning/dl-14_solution.py")
    shapes = dl14.trace_cnn_shapes()
    assert shapes["after_gap"] == (8, 32, 1, 1)
    fwd = dl14.fixed_cnn_image_forward(np.zeros((2, 16, 16, 3), dtype=np.uint8))
    assert fwd["input_nchw_shape"] == (2, 3, 16, 16)
    assert fwd["logits_shape"] == (2, 4)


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
    assert cv10.select_transfer_strategy(80, "low")["regime"] == "linear_probe"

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
    assert res["ap_per_class"][0] == 1.0
    gts_disjoint = [{"boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float64), "labels": np.array([0, 0])}]
    res2 = cv12.evaluate_map_single_threshold(preds, gts_disjoint, num_classes=1, iou_threshold=0.5)
    assert res2["ap_per_class"][0] == pytest.approx(0.5, abs=1e-4)

    cv14 = _load_module("solutions/computer-vision/cv-14_solution.py")
    seg = cv14.compute_segmentation_metrics(np.zeros((3, 3)), np.zeros((3, 3)), threshold=0.5, eps=0.0)
    assert seg["soft_dice"] == 1.0


def test_nlp12_vietnamese_review_preprocessing_and_subword_tokens() -> None:
    nlp12 = _load_module("solutions/nlp/nlp-12_solution.py")
    clean = nlp12.preprocess_vietnamese_review("<b>Pin</b> tụt nhanh!!!")
    assert clean == "pin tụt nhanh"
    toks = nlp12.extract_word_and_char3("<b>Pin</b> tụt nhanh!!!")
    assert "pin" in toks
    assert "c3:<pi" in toks


def test_applied_ai_hub_content_integrity() -> None:
    libs = json.loads((ROOT / "content" / "libraries" / "libraries.json").read_text(encoding="utf-8"))
    assert len(libs) == 24
    assert all(lib["snippet"].strip() for lib in libs)

    model_sel = json.loads((ROOT / "content" / "labs" / "model-selection.json").read_text(encoding="utf-8"))
    assert len(model_sel["domains"]) == 9

    reading_labs = json.loads((ROOT / "content" / "labs" / "code-reading-labs.json").read_text(encoding="utf-8"))
    assert len(reading_labs) == 16

    debugging_labs = json.loads((ROOT / "content" / "labs" / "debugging-labs.json").read_text(encoding="utf-8"))
    assert len(debugging_labs) == 18

    projects = json.loads((ROOT / "content" / "projects" / "projects.json").read_text(encoding="utf-8"))
    assert len(projects) == 15
    for proj in projects:
        assert (ROOT / proj["starterNotebook"]).is_file(), proj["starterNotebook"]
        assert (ROOT / proj["solutionNotebook"]).is_file(), proj["solutionNotebook"]
        assert (ROOT / "public" / "downloads" / proj["starterNotebook"]).is_file()
        assert (ROOT / "public" / "downloads" / proj["solutionNotebook"]).is_file()
