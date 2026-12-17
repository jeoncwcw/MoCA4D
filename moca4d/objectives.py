"""Supervision for one object observation or one multi-object transition window."""

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from moca4d.cuboids import _objective_with_target, encode_full, objective_full
from moca4d.models import CONFIG
from moca4d.motion_loss import dynamic_loss, track_loss

from .augmentation import augment_observation
from .cache import OnDemandFeatures
from .sampling import feedback_mode


def observation_loss(
    model,
    clip,
    target,
    taps,
    rng,
    device,
    adaptation,
    item=None,
    amp=False,
    augmentation_seed=None,
):
    if item is None:
        t = rng.randrange(len(clip.frames))
        obj = rng.randrange(len(clip.ids))
    else:
        obj, t = item
    k = torch.as_tensor(clip.inputs["K"][t : t + 1], device=device, dtype=torch.float32)
    box = torch.as_tensor(
        clip.inputs["boxes"][obj, t : t + 1], device=device, dtype=torch.float32
    )
    mask = torch.as_tensor(clip.inputs["valid_mask"][t : t + 1], device=device)
    if isinstance(taps, OnDemandFeatures):
        feature = taps.observation(t)
    else:
        feature = [f[None].to(device, dtype=torch.float32) for f in taps[t]]
    batch = dict(boxes=box, K_canvas=k)
    for key in ("gt_center", "gt_dims", "gt_rotation", "gt_corners"):
        batch[key] = torch.as_tensor(
            target[key][obj, t : t + 1], device=device, dtype=torch.float32
        )
    if augmentation_seed is not None:
        feature, mask, batch = augment_observation(feature, mask, batch, augmentation_seed)
        box, k = batch["boxes"], batch["K_canvas"]
    with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
        out = model(feature, box, mask, k)
    for pred in [*out["aux_outputs"], out]:
        for name in ("raw", "confidence"):
            pred[name] = pred[name].float()
    if adaptation:
        return objective_full(out, batch)[0]
    y = encode_full(batch)
    return sum(
        _objective_with_target(p["raw"], p["confidence"], batch, y)[0]
        for p in [*out["aux_outputs"], out]
    )


def motion_loss(
    model,
    clip,
    target,
    taps,
    rng,
    device,
    horizon,
    max_objects,
    flow,
    *,
    amp=False,
    recompute=False,
    self_probability=1.0,
    rollout_weight=0.1,
    feedback_key=None,
):
    steps = min(horizon, len(clip.frames) - 1)
    if steps < 1:
        raise ValueError("Motion supervision needs two frames")
    start = rng.randrange(len(clip.frames) - steps)
    sl = slice(start, start + steps + 1)
    pairs = clip.inputs.get("pair_valid")
    if pairs is not None and feedback_key is None:
        raise ValueError("Motion scenes with visibility gaps require --recipe paper")
    eligible = (
        list(range(len(clip.ids)))
        if pairs is None
        else np.flatnonzero(pairs[:, start : start + steps].any(1)).tolist()
    )
    ids = sorted(rng.sample(eligible, min(max_objects, len(eligible))))
    if not ids and flow is None:
        raise ValueError("No valid motion pairs or flow supervision in this window")
    n = len(ids)

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    boxes = tensor(clip.inputs["boxes"][ids, sl])
    mask = torch.as_tensor(clip.inputs["valid_mask"][sl], device=device)
    f = (
        taps.motion(sl)
        if isinstance(taps, OnDemandFeatures)
        else taps[sl, 0].to(device, dtype=torch.float32)
    )
    corners = tensor(target["corners"][ids, sl])
    batch = dict(
        corners=corners,
        valid=torch.ones(n, steps, device=device, dtype=torch.bool),
        A=tensor(target["A"][start : start + steps]).expand(n, -1, -1, -1),
        B=tensor(target["B"][ids, start : start + steps]),
    )
    if pairs is not None:
        batch["valid"] = torch.as_tensor(pairs[ids, start : start + steps], device=device)
    if flow is not None:
        length = len(clip.frames) - 1
        if (
            flow["valid"].shape != (length, 1369)
            or flow["valid"].dtype != bool
            or flow["flow"].shape != (length, 1369, 2)
            or not np.isfinite(flow["flow"]).all()
        ):
            raise ValueError(
                "Expected finite patch flow [T-1,1369,2] and boolean validity [T-1,1369]"
            )

    def predict(f0, f1, m0, m1, b0, b1, pivot):
        with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
            ctx = model.encode_pairs(f0, f1, m0, m1)
            if not len(pivot):
                matrices = pivot.new_empty((0, 4, 4))
                return matrices, matrices, pivot, ctx["flow"][0].float()
            a, b, _, aux = model.forward_encoded(
                ctx, b0, b1, previous_center=pivot, return_motion_aux=True
            )
        return a.float(), b.float(), aux["raw_translation"].float(), ctx["flow"][0].float()

    use_track = None
    if feedback_key is not None:
        seed, exposure, scene, adapt = feedback_key
        # Pretraining identifies objects by their source ID. Adaptation uses the
        # local index among the selected tracks, as in the batched decoder.
        use_track = torch.tensor(
            [
                feedback_mode(seed, exposure, scene, obj, self_probability)
                for obj in (range(n) if adapt else clip.ids[ids])
            ],
            device=device,
            dtype=torch.bool,
        )
    center = corners[:, 0].mean(1)
    cameras, objects, pivots, offsets = [], [], [], []
    flow_sum, flow_count = f.new_zeros(()), 0
    for t in range(steps):
        if t and use_track is not None:
            carry = use_track & batch["valid"][:, t - 1]
            center = torch.where(carry[:, None], center, corners[:, t].mean(1))
        elif t and self_probability < 1:
            use_pred = torch.tensor(
                [rng.random() < self_probability for _ in ids], device=device, dtype=torch.bool
            )
            center = torch.where(use_pred[:, None], center, corners[:, t].mean(1))
        active = (
            slice(None)
            if pairs is None
            else torch.nonzero(batch["valid"][:, t], as_tuple=True)[0]
        )
        inputs = (
            f[t : t + 1],
            f[t + 1 : t + 2],
            mask[t : t + 1],
            mask[t + 1 : t + 2],
            boxes[active, t],
            boxes[active, t + 1],
            center[active],
        )
        a, b, offset, predicted_flow = (
            checkpoint(predict, *inputs, use_reentrant=False) if recompute else predict(*inputs)
        )
        if pairs is not None:
            identity = torch.eye(4, device=device).expand(n, -1, -1)
            a = identity.index_copy(0, active, a)
            b = identity.index_copy(0, active, b)
            offset = center.new_zeros((n, 3)).index_copy(0, active, offset)
        cameras.append(a)
        objects.append(b)
        pivots.append(center)
        offsets.append(offset)
        matrix = a @ b
        center = (matrix[:, :3, :3] @ center[..., None]).squeeze(-1) + matrix[:, :3, 3]
        if flow is not None:
            flags = flow["valid"][start + t]
            if flags.any():
                valid = torch.as_tensor(flags, device=device)
                delta = predicted_flow[valid] - tensor(flow["flow"][start + t][flags])
                flow_sum = flow_sum + torch.linalg.vector_norm(delta, dim=-1).sum()
                flow_count += int(flags.sum())
    if not n:
        if not flow_count:
            raise ValueError("No supervised motion pairs or flow targets")
        return flow_sum / flow_count

    aux = dict(
        input_centers=torch.stack(pivots, 1),
        raw_translation=torch.stack(offsets, 1),
        parameterization="pivot",
    )
    if feedback_key is not None:
        losses = track_loss(
            torch.stack(cameras, 1),
            torch.stack(objects, 1),
            batch,
            CONFIG["loss"],
            rollout_weight,
            motion_aux=aux,
        )
        return losses["total"] + flow_sum / max(1, flow_count)
    losses, _ = dynamic_loss(
        torch.stack(cameras, 1),
        torch.stack(objects, 1),
        batch,
        CONFIG["loss"],
        steps,
        rollout_weight,
        motion_aux=aux,
    )
    return losses["total"] + flow_sum / max(1, flow_count)
