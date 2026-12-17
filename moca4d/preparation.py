"""Convert rectified RGB and metric camera-space labels to the shared clip format."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .artifacts import save_npz
from .data import Clip, validate_pose, validate_rotation
from .star import SIGNS

CANVAS = 518


@contextmanager
def new_clip(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "clip"
        (work / "rgb").mkdir(parents=True)
        yield work
        clip = Clip(work)
        if (work / "targets.npz").exists():
            with np.load(work / "targets.npz", allow_pickle=False) as labels:
                branch = "observation"
                if "A" in labels.files:
                    branch = "all" if "gt_center" in labels.files else "motion"
            clip.targets(branch)
        for frame in clip.frames:
            if not clip.path(frame).is_file():
                raise FileNotFoundError(clip.path(frame))
        work.rename(output)


def letterbox(width, height, *, nominal=False):
    """Return the exact pixel homography after integer, symmetric padding."""
    if min(width, height) < 1:
        raise ValueError("Invalid image dimensions")
    scale = CANVAS / max(width, height)
    if nominal:
        w, h = [max(1, round(v * scale)) for v in (width, height)]
    else:
        w, h = [max(2, 2 * round(v * scale / 2)) for v in (width, height)]
    x, y = (CANVAS - w) // 2, (CANVAS - h) // 2
    matrix = np.array([[w / width, 0, x], [0, h / height, y], [0, 0, 1.0]])
    if nominal:
        matrix[0, 0] = matrix[1, 1] = scale
    mask = np.zeros((CANVAS, CANVAS), bool)
    mask[y : y + h, x : x + w] = True
    return matrix, mask


def to_canvas(image, matrix, *, nominal=False, cubic=False):
    import cv2

    x, y = matrix[:2, 2].astype(int)
    w, h = CANVAS - 2 * x, CANVAS - 2 * y
    if nominal:
        w, h = (
            max(1, round(image.shape[1] * matrix[0, 0])),
            max(1, round(image.shape[0] * matrix[1, 1])),
        )
    interpolation = cv2.INTER_CUBIC if cubic and matrix[0, 0] > 1 else cv2.INTER_AREA
    out = np.zeros((CANVAS, CANVAS, 3), np.uint8)
    out[y : y + h, x : x + w] = cv2.resize(image, (w, h), interpolation=interpolation)
    return out


def observation_targets(center, rotation, size):
    """Use (L,H,W) local axes. Canonicalize only the observation representation."""
    center, rotation, size = (np.asarray(a, dtype=np.float64) for a in (center, rotation, size))
    validate_rotation(rotation)
    if size.shape != center.shape or (size <= 0).any():
        raise ValueError("Expected positive local XYZ lengths for every center")
    swap = size[..., 2] > size[..., 0]
    quarter = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    r = np.where(swap[..., None, None], rotation @ quarter, rotation)
    # Resolve the remaining half-turn ambiguity as in the observation loss.
    yaw = np.arctan2(-r[..., 2, 0], r[..., 0, 0])
    flip = (yaw < 0) | (yaw > np.pi - 1e-4)
    r = np.where(flip[..., None, None], r @ np.diag([-1.0, 1.0, -1.0]), r)
    xyz = np.where(swap[..., None], size[..., ::-1], size)
    corners = (SIGNS * xyz[..., None, :] / 2) @ r.swapaxes(-1, -2) + center[..., None, :]
    return dict(gt_center=center, gt_rotation=r, gt_dims=xyz[..., ::-1], gt_corners=corners)


def rigid_targets(corners, camera_world, *, rotation_reliable=None):
    """The camera poses map camera points to world coordinates, i.e. world_from_camera."""
    c = np.asarray(corners, dtype=np.float64)
    if c.ndim != 4 or c.shape[2:] != (8, 3):
        raise ValueError("Expected corners [N,T,8,3]")
    n, t = c.shape[:2]
    cw = np.asarray(camera_world, dtype=np.float64)
    if cw.shape != (t, 4, 4):
        raise ValueError("world_from_camera must have shape [T,4,4]")
    validate_pose(cw)
    axes = (c[..., [4, 2, 1], :] - c[..., :1, :]).swapaxes(-1, -2)
    size = np.linalg.norm(axes, axis=-2)
    if (size <= 1e-8).any() or not np.allclose(size, size[:, :1], atol=2e-4, rtol=1e-4):
        raise ValueError("Expected one rigid set of ordered corners per track")
    r = axes / size[..., None, :]
    validate_rotation(r)
    center = c.mean(axis=-2)
    predicted = (SIGNS * size[..., None, :] / 2) @ r.swapaxes(-1, -2) + center[..., None, :]
    if not np.allclose(predicted, c, atol=2e-4):
        raise ValueError("Reorder corners into binary XYZ order")
    obj = np.broadcast_to(np.eye(4), (n, t, 4, 4)).copy()
    obj[..., :3, :3] = r
    obj[..., :3, 3] = center
    A = np.linalg.inv(cw[1:]) @ cw[:-1]
    B = np.linalg.inv(A)[None] @ obj[:, 1:] @ np.linalg.inv(obj[:, :-1])
    out = observation_targets(center, r, size)
    out.update(A=A, B=B, corners=c, camera_world=cw, rotation_world=cw[None, :, :3, :3] @ r)
    if rotation_reliable is not None:
        out["rotation_reliable"] = np.asarray(rotation_reliable)
    return out


def runs(valid, links, minimum=1):
    """Group equal maximal visible intervals. Never propagate across an invalid edge."""
    valid, links = np.asarray(valid, bool), np.asarray(links, bool)
    if valid.ndim != 2 or links.shape != (len(valid), valid.shape[1] - 1) or minimum < 1:
        raise ValueError("Expected valid [N,T] and links [N,T-1], with positive minimum")
    intervals = {}
    for obj, ok in enumerate(valid):
        join = ok[1:] & ok[:-1] & links[obj]
        starts = np.flatnonzero(ok & ~np.r_[False, join])
        ends = np.flatnonzero(ok & ~np.r_[join, False]) + 1
        for start, end in zip(starts, ends, strict=True):
            if end - start >= minimum:
                intervals.setdefault((int(start), int(end)), []).append(obj)
    for (start, end), ids in sorted(intervals.items()):
        yield start, end, ids


def media_clip(images, spec, output, *, keep_source=False, targets=None, extra=None):
    """Consume an exact RGB sequence and unpadded pixel-space xyxy prompts."""
    b = np.asarray(spec["boxes"], dtype=np.float64)
    if b.ndim != 3 or b.shape[-1] != 4 or min(b.shape[:2]) < 1:
        raise ValueError("Expected [N,T,4] pixel xyxy boxes")
    n, t = b.shape[:2]
    ids = np.asarray(spec.get("object_id", np.arange(n)))
    if ids.shape != (n,):
        raise ValueError("Expected one integer ID per object")
    times = spec.get("timestamp_ns")
    if times is None:
        fps = float(spec["fps"])
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Expected positive fps")
        times = np.rint(np.arange(t) * 1e9 / fps).astype(np.int64)
    intrinsics = np.broadcast_to(np.asarray(spec["K"], dtype=np.float64), (t, 3, 3))
    frames = np.asarray(spec.get("frame", np.arange(t)))
    if frames.shape != (t,) or frames.dtype.kind not in "iu":
        raise ValueError("Expected one integer frame number per image")
    nominal = spec.get("canvas") == "omni3d"
    cubic = spec.get("canvas") in ("movi-f", "omni3d")
    with new_clip(output) as dst:
        if keep_source:
            (dst / "source").mkdir()
        for i, (raw, frame) in enumerate(zip(images, frames, strict=True)):
            if raw.ndim != 3 or raw.shape[-1] != 3 or raw.dtype != np.uint8:
                raise ValueError("Expected RGB uint8 images")
            if i == 0:
                height, width = raw.shape[:2]
                if not nominal and (
                    np.any(b < 0) or np.any(b > [width, height, width, height])
                ):
                    raise ValueError("Pixel prompts must fit inside the source image")
                H, mask = letterbox(width, height, nominal=nominal)
            if raw.shape[:2] != (height, width):
                raise ValueError("Frame resolution changed")
            Image.fromarray(to_canvas(raw, H, nominal=nominal, cubic=cubic)).save(
                dst / "rgb" / f"{frame:03d}.png"
            )
            if keep_source:
                Image.fromarray(raw).save(
                    dst / "source" / f"{frame:03d}.jpg", quality=96, subsampling=0
                )
        boxes = (b * np.tile(np.diag(H)[:2], 2) + np.tile(H[:2, 2], 2)) / CANVAS
        save_npz(
            dst / "inputs.npz",
            frame=frames,
            timestamp_ns=times,
            object_id=ids,
            K=H @ intrinsics,
            boxes=boxes if nominal else np.clip(boxes, 0, 1),
            valid_mask=np.broadcast_to(mask, (t, CANVAS, CANVAS)),
            canvas_from_source=H,
            source_wh=np.array([width, height]),
            **({"omni_prompt": np.array(True)} if nominal else {}),
            **({"pair_valid": spec["pair_valid"]} if "pair_valid" in spec else {}),
        )
        if targets is None and ("corners" in spec or "world_from_camera" in spec):
            targets = rigid_targets(
                spec["corners"],
                spec["world_from_camera"],
                rotation_reliable=spec.get("rotation_reliable"),
            )
        if targets is not None:
            save_npz(dst / "targets.npz", **targets)
        if extra is not None:
            extra(dst, H)
