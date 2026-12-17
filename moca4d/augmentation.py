"""Observation augmentation on the frozen 518 px canvas, shared by both paper stages."""

import math

import torch
from torch.nn import functional as F


def _grid(inverse, side):
    axis = (torch.arange(side, dtype=torch.float32) + 0.5) * 518 / side
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    xy = torch.stack((x, y, torch.ones_like(x)), -1) @ inverse.T
    return (xy[..., :2] / 518 * 2 - 1).unsqueeze(0)


def augment_observation(features, mask, batch, seed):
    """Apply one draw to all taps, content mask, prompt, calibration and 3D labels.

    Use a CPU generator so a given sample has the same transform on every rank.
    Inputs have a leading singleton batch dimension. Cached tensors stay immutable.
    """
    rng = torch.Generator().manual_seed(int(seed))

    def rand():
        return torch.rand((), generator=rng).item()

    box = batch["boxes"][0].cpu() * 518
    for attempt in range(11):
        scale = 0.75 + 0.5 * rand() if attempt < 10 else 1.0
        offset = 259 * (1 - scale)
        mapped = box * scale + offset
        center = (mapped[:2] + mapped[2:]) / 2
        if (
            (mapped[2:] > 0).all()
            and (mapped[:2] < 518).all()
            and (center >= 0).all()
            and (center < 518).all()
        ):
            break
    flip = rand() < 0.5
    affine = torch.tensor(
        [[scale, 0.0, offset], [0.0, scale, offset], [0.0, 0.0, 1.0]], dtype=torch.float32
    )
    reflection = torch.eye(3, dtype=torch.float32)
    if flip:
        reflection[0, 0] = -1
        mirror = reflection.clone()
        mirror[0, 2] = 518
        affine = mirror @ affine
    ends = (torch.cat((box.reshape(2, 2), torch.ones(2, 1)), dim=-1) @ affine.T)[:, :2]
    prompt = torch.cat((ends.amin(0), ends.amax(0))).clamp(0, 518)
    u = rand()
    sigma = 0.0 if u < 0.5 else 0.1 if u < 0.9 else 0.2
    wh = prompt[2:] - prompt[:2]
    cap = 10.277777777777779
    noise = (torch.randn(4, generator=rng) * wh.repeat(2) * sigma).clamp(-cap, cap)
    noisy = (prompt + noise).clamp(0, 518)
    if (noisy[2:] > noisy[:2]).all():
        prompt = noisy

    target = dict(batch)
    device = batch["boxes"].device
    target["boxes"] = (prompt / 518)[None].to(device)
    target["K_canvas"] = (affine @ batch["K_canvas"][0].cpu() @ reflection)[None].to(device)
    if flip:
        r = reflection.to(device)
        target["gt_center"] = batch["gt_center"] @ r
        target["gt_corners"] = batch["gt_corners"] @ r
        target["gt_rotation"] = r @ batch["gt_rotation"] @ r

    inverse = torch.linalg.inv(affine)
    valid = F.grid_sample(
        mask[:, None].float(),
        _grid(inverse, 518).to(mask.device),
        mode="nearest",
        padding_mode="zeros",
        align_corners=False,
    )[:, 0].bool()
    warped = []
    for tap in features:
        _, tokens, channels = tap.shape
        side = math.isqrt(tokens)
        image = tap.transpose(1, 2).reshape(1, channels, side, side).float()
        sampled = F.grid_sample(
            image,
            _grid(inverse, side).to(tap.device),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        warped.append(sampled.flatten(2).transpose(1, 2).to(tap.dtype))
    return warped, valid, target
