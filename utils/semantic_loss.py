"""
Semantic Loss Functions for Phase 3: Semantic Lifting into 4D Gaussians.

Provides loss functions to supervise per-Gaussian semantic features using
the 2D semantic labels and CLIP features extracted in Phase 2.

Supports two modes:
  - Cross-entropy loss against integer label maps
  - Cosine similarity loss against dense CLIP feature maps
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def semantic_cross_entropy_loss(
    rendered_logits: torch.Tensor,
    gt_labels: torch.Tensor,
    ignore_index: int = 0,
    conf: torch.Tensor = None,
) -> torch.Tensor:
    """Cross-entropy loss between rendered semantic logits and GT label map.

    Args:
        rendered_logits: (K, H, W) rendered per-pixel class logits from
            semantic Gaussian rasterization. K = number of semantic classes.
        gt_labels: (H, W) integer label map from Phase 2 (uint8).
            Label 0 = unlabeled/background (ignored by default).
            Labels 1..K correspond to semantic classes.
        ignore_index: Label value to ignore in loss computation.
        conf: Optional (H, W) per-pixel confidence weights in [0, 1].
            If None, every labeled pixel has weight 1 and the result is the
            plain mean CE over labeled pixels (identical to the original).

    Returns:
        Scalar (confidence-weighted) cross-entropy loss. Returns 0 (with grad
        path intact) if there are no labeled pixels.
    """
    logits = rendered_logits.unsqueeze(0)  # (1, K, H, W)
    target = gt_labels.unsqueeze(0).long()  # (1, H, W)

    # reduction="none" returns 0 at ignored pixels
    ce = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction="none")[0]
    w = (gt_labels != ignore_index).to(ce.dtype)
    if conf is not None:
        w = w * conf.to(ce.dtype)
    return (ce * w).sum() / w.sum().clamp_min(1e-6)


def semantic_cosine_loss(
    rendered_features: torch.Tensor,
    gt_features: torch.Tensor,
    valid_mask: torch.Tensor = None,
    conf: torch.Tensor = None,
) -> torch.Tensor:
    """Cosine similarity loss between rendered and GT feature maps.

    Maximizes cosine similarity between rendered per-pixel features
    and the ground-truth CLIP features from Phase 2.

    Args:
        rendered_features: (D, H, W) rendered per-pixel semantic features.
        gt_features: (D, H, W) ground-truth CLIP feature map.
        valid_mask: Optional (H, W) boolean mask. Only compute loss where True.
            Useful for ignoring unlabeled/background pixels.
        conf: Optional (H, W) per-pixel confidence weights in [0, 1]. If None,
            all valid pixels are weighted equally (original behaviour).

    Returns:
        Scalar cosine similarity loss (1 - weighted mean similarity).
    """
    D, H, W = rendered_features.shape

    # Reshape to (H*W, D)
    pred = rendered_features.permute(1, 2, 0).reshape(-1, D)  # (H*W, D)
    target = gt_features.permute(1, 2, 0).reshape(-1, D)      # (H*W, D)

    w = None
    if conf is not None:
        w = conf.reshape(-1).to(pred.dtype)  # (H*W,)

    if valid_mask is not None:
        mask_flat = valid_mask.reshape(-1)  # (H*W,)
        pred = pred[mask_flat]
        target = target[mask_flat]
        if w is not None:
            w = w[mask_flat]

    if pred.shape[0] == 0:
        return torch.tensor(0.0, device=rendered_features.device)

    # Normalize
    pred = F.normalize(pred, dim=-1)
    target = F.normalize(target, dim=-1)

    # Cosine similarity: 1 = identical, -1 = opposite
    similarity = (pred * target).sum(dim=-1)  # (N,)

    # Loss = 1 - (weighted) mean similarity (minimizing pushes toward 1)
    if w is None:
        return 1.0 - similarity.mean()
    return 1.0 - (w * similarity).sum() / w.sum().clamp_min(1e-6)


def semantic_mse_loss(
    rendered_features: torch.Tensor,
    gt_features: torch.Tensor,
    valid_mask: torch.Tensor = None,
    conf: torch.Tensor = None,
) -> torch.Tensor:
    """MSE loss between rendered and GT feature maps.

    Args:
        rendered_features: (D, H, W) rendered per-pixel semantic features.
        gt_features: (D, H, W) ground-truth feature map.
        valid_mask: Optional (H, W) boolean mask.
        conf: Optional (H, W) per-pixel confidence weights in [0, 1]. If None,
            all valid pixels are weighted equally (original behaviour).

    Returns:
        Scalar MSE loss.
    """
    if conf is None:
        if valid_mask is not None:
            mask = valid_mask.unsqueeze(0).expand_as(rendered_features)  # (D, H, W)
            diff = (rendered_features - gt_features) ** 2
            return diff[mask].mean()
        return F.mse_loss(rendered_features, gt_features)

    per_pixel = ((rendered_features - gt_features) ** 2).mean(dim=0)  # (H, W)
    w = conf.to(per_pixel.dtype)
    if valid_mask is not None:
        w = w * valid_mask.to(per_pixel.dtype)
    return (per_pixel * w).sum() / w.sum().clamp_min(1e-6)


def shape_confidence(
    conf: torch.Tensor,
    gamma: float = 1.0,
    thresh: float = 0.0,
) -> torch.Tensor:
    """Turn a raw confidence map into the weights used by the loss.

    gamma  > 1 sharpens (down-weights low-confidence pixels more strongly).
    thresh > 0 gives a hard gate: weight 1 where conf >= thresh, else 0.
    gamma=1, thresh=0 leaves the map unchanged.
    """
    if conf is None:
        return None
    if thresh and thresh > 0:
        return (conf >= thresh).to(conf.dtype)
    if gamma != 1.0:
        return conf.clamp_min(0.0) ** gamma
    return conf


def compute_semantic_loss(
    rendered_semantics: torch.Tensor,
    gt_labels: torch.Tensor = None,
    gt_features: torch.Tensor = None,
    loss_type: str = "cross_entropy",
    ignore_index: int = 0,
    conf: torch.Tensor = None,
) -> torch.Tensor:
    """Unified semantic loss computation.

    Args:
        rendered_semantics: Rendered semantic output from Gaussian rasterization.
            Shape depends on loss_type:
            - "cross_entropy": (K, H, W) class logits
            - "cosine": (D, H, W) feature vectors
        gt_labels: (H, W) integer label map (required for cross_entropy).
        gt_features: (D, H, W) CLIP feature map (required for cosine/mse).
        loss_type: One of "cross_entropy", "cosine", "mse".
        ignore_index: Label to ignore in cross-entropy.
        conf: Optional (H, W) per-pixel confidence weights (see
            shape_confidence). None = uniform weights (original behaviour).

    Returns:
        Scalar semantic loss value.
    """
    if loss_type == "cross_entropy":
        assert gt_labels is not None, "gt_labels required for cross_entropy loss"
        return semantic_cross_entropy_loss(rendered_semantics, gt_labels, ignore_index, conf)
    elif loss_type == "cosine":
        assert gt_features is not None, "gt_features required for cosine loss"
        valid_mask = None
        if gt_labels is not None:
            valid_mask = gt_labels > 0  # ignore unlabeled
        return semantic_cosine_loss(rendered_semantics, gt_features, valid_mask, conf)
    elif loss_type == "mse":
        assert gt_features is not None, "gt_features required for mse loss"
        valid_mask = None
        if gt_labels is not None:
            valid_mask = gt_labels > 0
        return semantic_mse_loss(rendered_semantics, gt_features, valid_mask, conf)
    else:
        raise ValueError(f"Unknown semantic loss type: {loss_type}")
