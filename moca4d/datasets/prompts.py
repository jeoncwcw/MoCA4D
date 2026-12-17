"""Prompt helpers. SAM 2 is an optional, separately installed preprocessing dependency."""

import numpy as np
import torch


def tight(mask):
    y, x = np.nonzero(mask)
    if not len(x):
        return np.full(4, np.nan)
    return np.array([x.min(), y.min(), x.max() + 1, y.max() + 1], dtype=float)


def projection(points, K, width, height):
    z = points @ K.T
    if z[:, 2].min() <= 0 or not np.isfinite(z).all():
        return np.full(4, np.nan)
    xy = z[:, :2] / z[:, 2:]
    return np.r_[xy.min(0), xy.max(0)].clip(0, [width, height, width, height])


def predictor(path, size, device):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    config = f"configs/sam2.1/sam2.1_hiera_{size}.yaml"
    return SAM2ImagePredictor(
        build_sam2(config, str(path), device=device, apply_postprocessing=False)
    )


@torch.inference_mode()
def segment(predictor, rgb, prompts, *, av2=False):
    """Derive visible boxes from masks. Reject AV2 masks outside their 3D projections."""
    predictor.set_image(rgb)
    out = np.full((len(prompts), 4), np.nan)
    for i, prompt in enumerate(prompts):
        if not np.isfinite(prompt).all() or (prompt[2:] <= prompt[:2]).any():
            continue
        masks, scores, _ = predictor.predict(
            box=prompt[None].astype(np.float32), multimask_output=False
        )
        mask = np.asarray(masks, dtype=bool).reshape(-1, *rgb.shape[:2])[0]
        if av2:
            y, x = np.where(mask)
            if len(x) < 16 or float(np.ravel(scores)[0]) < 0.8:
                continue
            inside = (
                (x >= prompt[0] - 2)
                & (x <= prompt[2] + 2)
                & (y >= prompt[1] - 2)
                & (y <= prompt[3] + 2)
            )
            if inside.mean() < 0.9:
                continue
        out[i] = tight(mask)
    return out
