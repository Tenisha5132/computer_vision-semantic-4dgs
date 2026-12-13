"""Checks that confidence weighting is a strict generalisation of the original losses."""
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from utils.semantic_loss import (
    compute_semantic_loss, semantic_cosine_loss, semantic_mse_loss, shape_confidence,
)


def _data(seed=0, K=5, H=8, W=8, D=6):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(K, H, W, generator=g)
    labels = torch.randint(0, K, (H, W), generator=g)
    feats = torch.randn(D, H, W, generator=g)
    gt = torch.randn(D, H, W, generator=g)
    conf = torch.rand(H, W, generator=g)
    return logits, labels, feats, gt, conf


def test_ce_conf_none_matches_original_mean():
    logits, labels, *_ = _data()
    ref = F.cross_entropy(logits[None], labels[None].long(), ignore_index=0, reduction="mean")
    got = compute_semantic_loss(logits, gt_labels=labels, loss_type="cross_entropy")
    assert torch.allclose(ref, got, atol=1e-6)


def test_ce_uniform_conf_equals_none():
    logits, labels, *_ = _data()
    a = compute_semantic_loss(logits, gt_labels=labels, loss_type="cross_entropy")
    b = compute_semantic_loss(logits, gt_labels=labels, loss_type="cross_entropy",
                              conf=torch.ones_like(labels, dtype=torch.float32))
    assert torch.allclose(a, b, atol=1e-6)


def test_ce_zero_conf_pixels_are_ignored():
    logits, labels, _, _, conf = _data()
    gate = (conf > 0.5).float()
    weighted = compute_semantic_loss(logits, gt_labels=labels, loss_type="cross_entropy", conf=gate)
    keep = (labels != 0) & (gate > 0)
    ref = F.cross_entropy(logits[None], labels[None].long(), reduction="none")[0][keep].mean()
    assert torch.allclose(weighted, ref, atol=1e-6)


def test_ce_no_labeled_pixels_is_zero_not_nan():
    logits, labels, *_ = _data()
    out = compute_semantic_loss(logits, gt_labels=torch.zeros_like(labels), loss_type="cross_entropy")
    assert torch.isfinite(out) and out.item() == 0.0


@pytest.mark.parametrize("fn", [semantic_cosine_loss, semantic_mse_loss])
def test_feature_losses_uniform_conf_equals_none(fn):
    _, labels, feats, gt, _ = _data()
    valid = labels > 0
    a = fn(feats, gt, valid)
    b = fn(feats, gt, valid, conf=torch.ones(labels.shape))
    assert torch.allclose(a, b, atol=1e-5)


def test_shape_confidence():
    c = torch.tensor([[0.2, 0.9]])
    assert torch.equal(shape_confidence(c), c)
    assert torch.allclose(shape_confidence(c, gamma=2.0), c ** 2)
    assert torch.equal(shape_confidence(c, thresh=0.5), torch.tensor([[0.0, 1.0]]))
    assert shape_confidence(None) is None
