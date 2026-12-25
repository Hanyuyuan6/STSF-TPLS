"""Checks behind the reported metrics: foreground mIoU/mDice against an independent confusion matrix,
exact cases (perfect prediction, WBC gray levels, Hadamard orthogonality), the parameter counts, the loss
schedule, and the vehicle-disjoint split.

Run:  pytest test/ -v   (needs the full environment; src.models imports torch, kornia and tensorboard)
"""
import os
from pathlib import Path

import numpy as np
import pytest

from scripts.prepare_seg_datasets import SegmentationDatasetPreparer
from src.datasets.specific_datasets import canonical_gray_map
from src.metrics.segmentation_metrics import batch_segmentation_metrics
from src.trainer import SegmentationTrainer
from src.utils.ghost_patterns import get_hadamard_matrix


def test_fg_metric_matches_independent_reference():
    """fg mIoU/mDice equal an independent numpy confusion-matrix computation on random inputs."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        C = int(rng.integers(2, 4))
        pred = rng.integers(0, C, size=(3, 32, 32))
        gt = rng.integers(0, C, size=(3, 32, 32))
        got = batch_segmentation_metrics(pred, gt, num_classes=C)
        cm = np.zeros((C, C), dtype=np.int64)
        for t, p in zip(gt.ravel(), pred.ravel()):
            cm[t, p] += 1
        iou = np.diag(cm) / (cm.sum(1) + cm.sum(0) - np.diag(cm) + 1e-8)
        dice = 2 * np.diag(cm) / (cm.sum(1) + cm.sum(0) + 1e-8)
        assert abs(got["miou_fg"] - float(np.nanmean(iou[1:]))) < 1e-6
        assert abs(got["mdice_fg"] - float(np.nanmean(dice[1:]))) < 1e-6


def test_identical_prediction_is_perfect():
    """A perfect prediction scores fg mIoU = fg mDice = 1."""
    rng = np.random.default_rng(1)
    gt = rng.integers(0, 3, size=(2, 24, 24))
    m = batch_segmentation_metrics(gt.copy(), gt.copy(), num_classes=3)
    assert abs(m["miou_fg"] - 1.0) < 1e-6
    assert abs(m["mdice_fg"] - 1.0) < 1e-6


def test_wbc_canonical_gray_map():
    """Gray levels 0/128/255 give classes 0/1/2; stray values below 128 snap to background."""
    assert canonical_gray_map([0, 128, 255], 3).tolist() == [0, 1, 2]
    d = canonical_gray_map([0, 2, 7, 25, 128, 255], 3)   # Dataset2/034-style stray noise
    assert d[4] == 1 and d[5] == 2 and d[1:4].tolist() == [0, 0, 0]
    # ranking the 6 distinct values would give 0..5
    assert d.tolist() != [0, 1, 2, 3, 4, 5]


def test_hadamard_rows_orthogonal_exact():
    """The first M natural-order Hadamard rows are +/-1 and orthogonal: the Gram matrix is N_cols * I."""
    N, M = 128 * 128, 512
    H = get_hadamard_matrix(N, M).astype(np.float64)
    assert np.abs(H @ H.T - N * np.eye(M)).max() == 0.0


@pytest.mark.parametrize("cfg,claim,tol", [
    ("rev_carvana_tpls", 36.8, 0.15),  # STSF (GRUUNetPP), 36.8481M
    ("rev_carvana_fcn", 30.2, 0.15),           # SPIFS (FCNUNetPP)
    ("rev_carvana_traditional", 29.4, 0.15),   # U-Net++ (BaselineUNetPP)
])
def test_param_counts_match_release(cfg, claim, tol):
    """Each architecture built from its shipped config has the reported parameter count."""
    import yaml
    import src.models as models
    p = os.path.join(os.path.dirname(__file__), "..", "configs", "experiments", cfg + ".yaml")
    c = yaml.safe_load(open(p, encoding="utf-8"))
    model = getattr(models, c["model"]["name"])(**c["model"]["params"])
    n = sum(pp.numel() for pp in model.parameters()) / 1e6
    assert abs(n - claim) <= tol, f"{cfg}={n:.2f}M expected {claim}±{tol}"


def test_tpls_adaptive_schedule_boundaries():
    trainer = SegmentationTrainer.__new__(SegmentationTrainer)
    trainer.use_adaptive = True
    trainer.base_seg_weight = 2.0
    trainer.base_aux_weight = 3.0
    trainer.stage1_epochs = 2
    trainer.stage2_epochs = 3
    trainer.stage1_weights = (0.1, 0.9)
    trainer.stage2_weights = (0.5, 0.5)
    trainer.stage3_weights = (0.9, 0.1)

    assert trainer._get_adaptive_weights(1) == pytest.approx((0.2, 2.7))
    assert trainer._get_adaptive_weights(2) == pytest.approx((0.2, 2.7))
    assert trainer._get_adaptive_weights(3) == pytest.approx((1.0, 1.5))
    assert trainer._get_adaptive_weights(5) == pytest.approx((1.0, 1.5))
    assert trainer._get_adaptive_weights(6) == pytest.approx((1.8, 0.3))


def _car_ids(items):
    return {image.stem.rsplit('_', 1)[0] for image, _ in items}


def test_grouped_split_is_deterministic_and_car_disjoint():
    pairs = []
    for car in range(12):
        for view in range(2):
            image = Path(f'car{car:02d}_{view:02d}.jpg')
            pairs.append((image, Path(f'car{car:02d}_{view:02d}_mask.gif')))
    preparer = SegmentationDatasetPreparer.__new__(SegmentationDatasetPreparer)

    first = preparer._grouped_three_way_split(
        pairs, val_ratio=0.2, test_ratio=0.2, group_by='carid', seed=42)
    second = preparer._grouped_three_way_split(
        pairs, val_ratio=0.2, test_ratio=0.2, group_by='carid', seed=42)
    assert first == second
    train_ids, val_ids, test_ids = map(_car_ids, first)
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert sum(map(len, first)) == len(pairs)
