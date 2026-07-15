"""Counterfactual camera trajectory utilities for Counterfactual Forcing."""

import torch


def make_delta_negated_viewmats(viewmats: torch.Tensor) -> torch.Tensor:
    """Return counterfactual viewmats by negating each per-frame SE(3) delta.

    Args:
        viewmats: (B, F, 4, 4) w2c matrices normalized so viewmats[:, 0] = I.

    Returns:
        viewmats_cf: (B, F, 4, 4) with each per-frame motion reversed and
            re-integrated from the same frame-0 pose.
    """
    B, F, _, _ = viewmats.shape
    orig_dtype = viewmats.dtype
    viewmats = viewmats.float()  # linalg.inv requires float32+

    # Per-frame deltas: delta_k = W_k @ inv(W_{k-1})
    W_prev = viewmats[:, :-1]                       # (B, F-1, 4, 4)
    W_curr = viewmats[:, 1:]                         # (B, F-1, 4, 4)
    W_prev_inv = torch.linalg.inv(W_prev)
    delta = W_curr @ W_prev_inv                      # (B, F-1, 4, 4)

    # SE(3) inverse: [R|t]^{-1} = [R^T | -R^T t]
    R_d = delta[..., :3, :3]
    t_d = delta[..., :3, 3:4]
    R_cf = R_d.transpose(-1, -2)
    t_cf = -(R_cf @ t_d)
    delta_cf = torch.zeros_like(delta)
    delta_cf[..., :3, :3] = R_cf
    delta_cf[..., :3, 3:4] = t_cf
    delta_cf[..., 3, 3] = 1.0

    # Re-integrate from the same frame-0 pose
    viewmats_cf = torch.zeros_like(viewmats)
    viewmats_cf[:, 0] = viewmats[:, 0]
    for k in range(1, F):
        viewmats_cf[:, k] = delta_cf[:, k - 1] @ viewmats_cf[:, k - 1]

    return viewmats_cf.to(orig_dtype)


def make_static_viewmats(viewmats: torch.Tensor) -> torch.Tensor:
    """Return the "no motion" trajectory: frame-0 pose repeated for all frames.

    Used as the action-dropped branch for action-CFG distillation. Since
    viewmats are normalized so viewmats[:, 0] = I, this is the identity
    trajectory — a static camera. Kept general (repeats frame 0) in case the
    normalization convention changes.

    Args:
        viewmats: (B, F, 4, 4) w2c matrices.

    Returns:
        viewmats_static: (B, F, 4, 4) with every frame equal to frame 0.
    """
    B, F, _, _ = viewmats.shape
    return viewmats[:, :1].expand(B, F, 4, 4).contiguous()


def make_translation_negated_viewmats(viewmats: torch.Tensor) -> torch.Tensor:
    """Sanity-check counterfactual: negate translation, keep rotation unchanged.

    Less physically rigorous than make_delta_negated_viewmats (decouples R and t
    for large motions) but useful as a fast smoke test.

    Args:
        viewmats: (B, F, 4, 4)

    Returns:
        viewmats_cf: (B, F, 4, 4) with translations negated.
    """
    viewmats_cf = viewmats.clone()
    viewmats_cf[..., :3, 3] = -viewmats[..., :3, 3]
    return viewmats_cf
