"""FP32 direct A/B supervision and unreseeded cuboid rollout."""

import math

import torch
from torch.nn import functional as F

from .layers.geometry import displacement_at_pivot


def rotation_angle(predicted, target):
    """SO(3) geodesic in radians, exact zero and finite gradient at identity."""
    relative = predicted.float().transpose(-1, -2) @ target.float()
    skew = (
        torch.stack(
            (
                relative[..., 2, 1] - relative[..., 1, 2],
                relative[..., 0, 2] - relative[..., 2, 0],
                relative[..., 1, 0] - relative[..., 0, 1],
            ),
            -1,
        )
        * 0.5
    )
    sine = torch.linalg.vector_norm(skew, dim=-1)
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5).clamp(-1, 1)
    return torch.atan2(sine, cosine)


def validate_b_rotation_penalty(cfg):
    """Return the opt-in B penalty and its positive threshold in radians."""
    kind = cfg.get("B_rotation_penalty", "angle")
    if kind not in ("angle", "huber"):
        raise ValueError("B_rotation_penalty must be angle or huber")
    delta_deg = cfg.get("B_rotation_huber_delta_deg", 5.0)
    if type(delta_deg) not in (int, float) or not math.isfinite(delta_deg) or delta_deg <= 0:
        raise ValueError("B_rotation_huber_delta_deg must be finite and positive")
    return kind, math.radians(delta_deg)


def b_rotation_objective(angle, cfg):
    """Keep unit large-error gradient; smoothly reduce small B-angle gradients."""
    kind, delta = validate_b_rotation_penalty(cfg)
    if kind == "angle":
        return angle
    return F.smooth_l1_loss(angle, torch.zeros_like(angle), beta=delta, reduction="none")


def rollout_corners(A, B, initial):
    """A/B [batch,H,4,4] -> corners [batch,H+1,8,3], including the GT seed.

    B acts in the previous-camera frame; A then changes camera frame.
    Never replace an intermediate prediction with later GT corners.
    """
    if A.ndim != 4 or A.shape[-2:] != (4, 4) or B.shape != A.shape:
        raise ValueError("Rollout A/B must have matching [batch,transitions,4,4] shapes")
    if initial.shape != (A.shape[0], 8, 3):
        raise ValueError("Rollout seed must be [batch,8,3]")
    corners = [initial.float()]
    for t in range(A.shape[1]):
        transform = A[:, t].float() @ B[:, t].float()
        corners.append(
            corners[-1] @ transform[:, :3, :3].transpose(-1, -2) + transform[:, None, :3, 3]
        )
    return torch.stack(corners, 1)


def _mean(value, mask):
    if value.shape != mask.shape or mask.dtype != torch.bool or not mask.any():
        raise ValueError(
            "Loss requires matching [batch,transitions] values and nonempty boolean validity"
        )
    return value.masked_select(mask).mean()


def validate_motion_aux(motion_aux, valid):
    """Validate the raw object translation and the actual decoder pivot."""
    if not isinstance(motion_aux, dict) or motion_aux.get("parameterization") not in (
        "origin",
        "pivot",
    ):
        raise ValueError("motion_aux requires origin/pivot parameterization")
    for key in ("input_centers", "raw_translation"):
        value = motion_aux.get(key)
        if not isinstance(value, torch.Tensor) or value.shape != (*valid.shape, 3):
            raise ValueError(f"motion_aux.{key} must be [batch,transitions,3]")
        if value.device != valid.device or not torch.isfinite(value).all():
            raise ValueError(f"motion_aux.{key} must be finite and on the validity device")


def direct_motion_losses(A, B, batch, cfg, *, motion_aux=None):
    """One direct supervision term per valid pair, independent of windows."""
    valid = batch["valid"]
    expected = (*valid.shape, 4, 4)
    if (
        A.shape != expected
        or B.shape != expected
        or batch["A"].shape != expected
        or batch["B"].shape != expected
    ):
        raise ValueError(f"Motion shapes must equal {expected}")
    if motion_aux is not None:
        validate_motion_aux(motion_aux, valid)
    rotation_penalty, _ = validate_b_rotation_penalty(cfg)
    scale, beta = cfg["translation_scale"], cfg["translation_beta"]
    losses = {}
    for label, predicted, target in (("A", A, batch["A"]), ("B", B, batch["B"])):
        angle = rotation_angle(predicted[..., :3, :3], target[..., :3, :3])
        # Preserve the existing raw-angle reporting contract for both heads.
        losses[f"{label}_rotation"] = _mean(angle, valid)
        if label == "B" and rotation_penalty == "huber":
            losses["B_rotation_objective"] = _mean(b_rotation_objective(angle, cfg), valid)
        name = f"{label}_translation"
        prediction, translation_target = (
            predicted[..., :3, 3].float(),
            target[..., :3, 3].float(),
        )
        if (
            label == "B"
            and motion_aux is not None
            and motion_aux["parameterization"] == "pivot"
        ):
            # Only the label pivot is detached. The model's geometric pivot
            # and all state recurrence remain differentiable.
            name = "B_displacement"
            prediction = motion_aux["raw_translation"].float()
            translation_target = displacement_at_pivot(
                target, motion_aux["input_centers"].detach()
            )
        error = F.smooth_l1_loss(
            prediction / scale, translation_target / scale, beta=beta, reduction="none"
        ).mean(-1)
        losses[name] = _mean(error, valid)
    return losses


def weighted_direct_motion_loss(losses, cfg):
    """Weight each objective once while retaining raw-angle diagnostics."""
    return sum(
        cfg[f"{'B_translation' if key == 'B_displacement' else key}_weight"]
        * (losses.get("B_rotation_objective", value) if key == "B_rotation" else value)
        for key, value in losses.items()
        if key != "B_rotation_objective"
    )


def rollout_corner_loss(A, B, batch, cfg, rollout_horizon, *, rollout_start=0):
    """A single window with one GT seed and differentiable geometry."""
    if not 1 <= rollout_horizon <= A.shape[1]:
        raise ValueError("Invalid rollout horizon")
    if type(rollout_start) is not int or not 0 <= rollout_start <= A.shape[1] - rollout_horizon:
        raise ValueError("Invalid rollout start")
    start, stop = rollout_start, rollout_start + rollout_horizon
    predicted_corners = rollout_corners(
        A[:, start:stop], B[:, start:stop], batch["corners"][:, start]
    )
    rollout_valid = batch["valid"][:, start:stop].to(torch.int64).cumprod(1).bool()
    error = F.smooth_l1_loss(
        predicted_corners[:, 1:] / cfg["corner_scale"],
        batch["corners"][:, start + 1 : stop + 1].float() / cfg["corner_scale"],
        beta=cfg["corner_beta"],
        reduction="none",
    ).mean((-1, -2))
    return _mean(error, rollout_valid), predicted_corners


def dynamic_loss(
    A, B, batch, cfg, rollout_horizon, rollout_weight, *, rollout_start=0, motion_aux=None
):
    """Horizon counts transitions from rollout_start; direct losses cover all pairs.

    TBPTT detaches only transformer state. Geometry remains differentiable
    across the selected rollout horizon, with no GT reseeding or detachment.
    Start defaults to zero for compatibility; seed GT only at window start.
    Returns losses and only the supervised window corners [batch,H+1,8,3].
    Full-sequence evaluation uses dynamic_metrics/rollout_corners separately.
    """
    losses = direct_motion_losses(A, B, batch, cfg, motion_aux=motion_aux)
    total = weighted_direct_motion_loss(losses, cfg)
    losses["rollout"], predicted_corners = rollout_corner_loss(
        A, B, batch, cfg, rollout_horizon, rollout_start=rollout_start
    )
    losses["total"] = total + rollout_weight * losses["rollout"]
    return losses, predicted_corners


def loss_windows(valid, horizon=8):
    """Partition a track into nonoverlapping windows without crossing a gap."""
    if horizon < 1:
        raise ValueError("Loss horizon must be positive")
    start = None
    for t, visible in enumerate([*valid, False]):
        if start is not None and (not visible or t - start == horizon):
            yield start, t - start
            start = None
        if start is None and visible:
            start = t


def track_loss(A, B, batch, cfg, rollout_weight, *, motion_aux, horizon=8):
    """Equal track means, with window contributions weighted by transition count.

    Direct supervision sees every valid pair exactly once. Each rollout loss has a
    fresh GT corner seed. A, B and the decoder pivots retain the full graph.
    """
    validate_motion_aux(motion_aux, batch["valid"])
    totals = {}
    for i, flags in enumerate(batch["valid"].tolist()):
        windows = list(loss_windows(flags, horizon))
        if not windows:
            raise ValueError("A supervised object needs at least one visible pair")
        sl = slice(i, i + 1)
        one = {k: v[sl] for k, v in batch.items()}
        aux = {k: v[sl] if torch.is_tensor(v) else v for k, v in motion_aux.items()}
        losses = direct_motion_losses(A[sl], B[sl], one, cfg, motion_aux=aux)
        total = weighted_direct_motion_loss(losses, cfg)
        length = sum(flags)
        losses["rollout"] = sum(
            rollout_corner_loss(A[sl], B[sl], one, cfg, h, rollout_start=t)[0] * (h / length)
            for t, h in windows
        )
        losses["total"] = total + rollout_weight * losses["rollout"]
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + value / len(A)
    return totals
