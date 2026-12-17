import itertools
import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

SIGNS = list(itertools.product((-1.0, 1.0), repeat=3))


def rotation6d(x):
    a = F.normalize(x[..., :3], dim=-1, eps=1e-8)
    b0 = x[..., 3:6] - (a * x[..., 3:6]).sum(-1, keepdim=True) * a
    b = F.normalize(b0, dim=-1, eps=1e-8)
    return torch.stack((a, b, torch.cross(a, b, dim=-1)), dim=-2)


def corners(center, dims, rotation):
    # dims coder [W,L,H], local coordinates [L,H,W]
    signs = center.new_tensor(SIGNS)
    local = signs[None] * dims[:, None, [1, 2, 0]] / 2
    return local @ rotation.transpose(-1, -2) + center[:, None, :]


def project(points, K):
    p = points @ K.transpose(-1, -2)
    return p[..., :2] / p[..., 2:3].clamp_min(1e-8)


def validate_targets(batch):
    """Validate raw affine annotation convention without imposing orthogonality."""
    c, d, r = batch["gt_center"], batch["gt_dims"][:, [0, 2, 1]], batch["gt_rotation"]
    generated = corners(c, d, r)
    distances = torch.linalg.vector_norm(
        generated[:, :, None, :] - batch["gt_corners"][:, None, :, :], dim=-1
    )
    error = distances.min(-1).values.max(-1).values
    tol = 1e-4 + 2e-5 * d.max(-1).values
    if torch.any(error > tol):
        raise ValueError(
            "Omni3D dimensions/rotation disagree with raw vertices: max error "
            + str(error.max().item())
        )
    return error


def encode(batch):
    validate_targets(batch)
    center, K = batch["gt_center"], batch["K_canvas"]
    if torch.any(center[:, 2] <= 0) or torch.any(batch["gt_dims"] <= 0):
        raise ValueError("Positive center depth and dimensions required")
    uv = project(center[:, None, :], K)[:, 0]
    box = batch["boxes"] * 518.0
    box_center = (box[:, :2] + box[:, 2:]) / 2
    # WildDet COCO3D loader: scipy.spatial.transform.Rotation.from_matrix.
    matrices = Rotation.from_matrix(
        batch["gt_rotation"].detach().cpu().numpy().astype(np.float64)
    ).as_matrix()
    r = torch.as_tensor(matrices, device=center.device, dtype=center.dtype)
    return torch.cat(
        (
            (uv - box_center) / 10,
            2 * center[:, 2:3].log(),
            2 * batch["gt_dims"][:, [0, 2, 1]].log(),
            r[:, :2, :].reshape(-1, 6),
        ),
        dim=-1,
    )


def decode(raw, batch):
    raw = raw.float()
    box = batch["boxes"] * 518.0
    uv = (box[:, :2] + box[:, 2:]) / 2 + 10 * raw[:, :2]
    z = torch.exp(raw[:, 2:3] / 2)
    K = batch["K_canvas"]
    ray = torch.linalg.solve(
        K, torch.cat((uv, torch.ones_like(z)), dim=-1).unsqueeze(-1)
    ).squeeze(-1)
    center = ray * z
    dims = torch.exp(raw[:, 3:6] / 2)
    r = rotation6d(raw[:, 6:12])
    verts = corners(center, dims, r)
    return {
        "center": center,
        "dims": dims,
        "rotation": r,
        "corners": verts,
        "uv": project(verts, K),
    }


def prism_iou(a, b):
    """Detached BEV XZ convex hull intersection times Y overlap; consistent vertices.

    This deliberately differs from upstream iou_3d_safe, whose dimension labels
    do not match the coder; no dimension swapping is used here.
    """
    a, b = np.asarray(a), np.asarray(b)
    try:
        pa = a[ConvexHull(a[:, [0, 2]]).vertices][:, [0, 2]]
        pb = b[ConvexHull(b[:, [0, 2]]).vertices][:, [0, 2]]

        def area(poly):
            if len(poly) < 3:
                return 0.0
            return (
                abs(
                    float(
                        np.dot(poly[:, 0], np.roll(poly[:, 1], -1))
                        - np.dot(poly[:, 1], np.roll(poly[:, 0], -1))
                    )
                )
                / 2
            )

        poly = pa
        for start, end in zip(pb, np.roll(pb, -1, axis=0)):
            if not len(poly):
                break

            def cross(v, w):
                return v[0] * w[1] - v[1] * w[0]

            edge = end - start
            out = []
            for x, y in zip(poly, np.roll(poly, -1, axis=0)):
                dx, dy = cross(edge, x - start), cross(edge, y - start)
                if dx >= -1e-12:
                    out.append(x)
                if (dx < 0) != (dy < 0):
                    out.append(x + (y - x) * dx / (dx - dy))
            poly = np.asarray(out).reshape(-1, 2)
        h = max(0.0, min(a[:, 1].max(), b[:, 1].max()) - max(a[:, 1].min(), b[:, 1].min()))
        inter = area(poly) * h
        va = area(pa) * np.ptp(a[:, 1])
        vb = area(pb) * np.ptp(b[:, 1])
        return float(inter / max(va + vb - inter, 1e-12))
    except Exception:
        return 0.0


def _objective_with_target(raw, conf, batch, target):
    raw, conf = raw.float(), conf.float()
    decoded = decode(raw, batch)
    err = (raw - target).abs()
    groups = {
        "center": err[:, :2].sum(-1).mean(),
        "depth": err[:, 2].mean(),
        "dims": err[:, 3:6].sum(-1).mean(),
        "rotation": err[:, 6:].sum(-1).mean(),
    }
    with torch.no_grad():
        pred = decoded["corners"].detach().cpu().numpy()
        gt = batch["gt_corners"].detach().cpu().numpy()
        iou = raw.new_tensor([prism_iou(p, g) for p, g in zip(pred, gt)])
        q = (
            0.7
            * torch.exp(-torch.abs((decoded["center"][:, 2] / batch["gt_center"][:, 2]).log()))
            + 0.3 * iou
        )
        s = conf.reshape(-1).sigmoid()
        t = (s.pow(0.25) * q.pow(0.75)).clamp_min(0.01)
    # Match one positive O2O contribution per prompt at upstream Q=200:
    # 5 * 20 / 200 = 0.5. This does not reproduce negative or O2M gradients.
    groups["confidence_raw"] = F.binary_cross_entropy_with_logits(conf.reshape(-1), t)
    groups["confidence"] = 0.5 * groups["confidence_raw"]
    total = sum(groups[k] for k in ("center", "depth", "dims", "rotation", "confidence"))
    return total, groups, decoded


def canonicalize(r, dims):
    swap = dims[:, 0] > dims[:, 1]
    turn = r.new_tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    r = torch.where(swap[:, None, None], r @ turn, r)
    dims = torch.where(swap[:, None], dims[:, [1, 0, 2]], dims)
    # Vis4D rotation_matrix_yaw(OPENCV) uses the first YZX Euler angle.
    yaw = torch.atan2(-r[:, 2, 0], r[:, 0, 0])
    reverse = (yaw < 0) | (yaw > math.pi - 1e-4)
    half = r.new_tensor([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    return torch.where(reverse[:, None, None], r @ half, r), dims


def encode_full(batch, canonical_rotation=True):
    if not canonical_rotation:
        return encode(batch)
    validate_targets(batch)
    center = batch["gt_center"]
    K = batch["K_canvas"]
    dims = batch["gt_dims"][:, [0, 2, 1]]
    matrices = Rotation.from_matrix(
        batch["gt_rotation"].detach().cpu().numpy().astype("float64")
    ).as_matrix()
    r = torch.as_tensor(matrices, device=center.device, dtype=center.dtype)
    r, dims = canonicalize(r, dims)
    uv = project(center[:, None, :], K)[:, 0]
    box = batch["boxes"] * 518
    bc = (box[:, :2] + box[:, 2:]) / 2
    return torch.cat(
        ((uv - bc) / 10, 2 * center[:, 2:3].log(), 2 * dims.log(), r[:, :2, :].reshape(-1, 6)),
        dim=-1,
    )


def decode_full(raw, batch, canonical_rotation=True):
    decoded = decode(raw, batch)
    if canonical_rotation:
        r, dims = canonicalize(decoded["rotation"], decoded["dims"])
        verts = corners(decoded["center"], dims, r)
        decoded.update(
            rotation=r, dims=dims, corners=verts, uv=project(verts, batch["K_canvas"])
        )
    return decoded


@lru_cache(maxsize=16)
def _symmetries(device, dtype):
    out = []
    for p in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            s = torch.eye(3, dtype=torch.float32)[:, list(p)] * torch.tensor(signs)
            if torch.det(s) > 0.5:
                out.append(s)
    return torch.stack(out).to(device=device, dtype=dtype)


def symmetries(reference):
    return _symmetries(reference.device, reference.dtype)


@torch.no_grad()
def equivalent_targets(batch, canonical_rotation=True):
    base = encode_full(batch, canonical_rotation).float()
    S = symmetries(base)
    R = rotation6d(base[:, 6:12])
    rs = R[:, None] @ S[None]
    # coder [W,L,H] -> local XYZ [L,H,W]; transform lengths with abs(S).
    xyz = torch.exp(base[:, 3:6] / 2)[:, [1, 2, 0]]
    sizes = torch.einsum("bi,kij->bkj", xyz, S.abs())[:, :, [2, 0, 1]]
    return torch.cat(
        (
            base[:, None, :3].expand(-1, len(S), -1),
            2 * sizes.log(),
            rs[:, :, :2, :].reshape(-1, len(S), 6),
        ),
        dim=-1,
    )


@torch.no_grad()
def select_target(raw, candidates):
    # One shared correspondence: never minimize rotation and size separately.
    cost = (raw.detach().float()[:, None, 3:12] - candidates[:, :, 3:12]).abs().sum(-1)
    return candidates[torch.arange(len(raw), device=raw.device), cost.argmin(-1)]


def objective_full(pred, batch, canonical_rotation=True):
    candidates = equivalent_targets(batch, canonical_rotation)
    target = select_target(pred["raw"], candidates)
    final, groups, decoded = _objective_with_target(
        pred["raw"], pred["confidence"], batch, target
    )
    terms = {"final_" + k: v for k, v in groups.items()}
    terms["final_total"] = final
    aux = final.new_zeros(())
    for i, layer in enumerate(pred.get("aux_outputs", [])):
        target = select_target(layer["raw"], candidates)
        value, parts, _ = _objective_with_target(
            layer["raw"], layer["confidence"], batch, target
        )
        terms.update({f"aux_{i}_{k}": v for k, v in parts.items()})
        terms[f"aux_{i}_total"] = value
        aux = aux + value
    terms["aux_total"] = aux
    return final + aux, terms, decoded
