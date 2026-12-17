"""Order-independent convex 3D IoU for oriented boxes, float64 geometry."""

import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import cdist

from .star import Cuboid, align, from_corners, polar, rotation_matrix


def iou3d(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if (
        a.shape != (8, 3)
        or b.shape != (8, 3)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Invalid corners")
    if (a.max(0) <= b.min(0)).any() or (b.max(0) <= a.min(0)).any():
        return 0.0
    origin = b.mean(0)
    scale = max(np.ptp(b, axis=0).max(), 1e-9)
    a = (a - origin) / scale
    b = (b - origin) / scale
    ha, hb = ConvexHull(a), ConvexHull(b)
    planes = np.unique(np.round(np.concatenate([ha.equations, hb.equations]), 12), axis=0)
    # Every intersection vertex is the intersection of at least three boundary planes.
    ix = np.array(list(itertools.combinations(range(len(planes)), 3)))
    m = planes[ix, :3]
    v = -planes[ix, 3]
    keep = np.abs(np.linalg.det(m)) > 1e-10
    points = np.linalg.solve(m[keep], v[keep, ..., None])[..., 0]
    points = points[np.all(points @ planes[:, :3].T + planes[:, 3] <= 1e-8, axis=1)]
    if len(points) < 4:
        return 0.0
    try:
        intersection = ConvexHull(points).volume
    except QhullError:
        return 0.0
    return float(np.clip(intersection / (ha.volume + hb.volume - intersection), 0, 1))


def angle_deg(delta):
    r = polar(delta)
    skew = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return float(np.degrees(np.arctan2(np.linalg.norm(skew), np.trace(r) - 1.0)))


def lifting_metrics(prediction, truth, K, reference=None):
    """PAG on the 512-pixel reference canvas, NHD and raw oriented 3D IoU.

    reference may contain (original intrinsics, image width and height) for
    images with rounded letterbox padding. Depth uses the UV assignment.
    """
    if reference is None:
        scale = 512 / 518
        projection = K
    else:
        projection, wh = reference
        scale = 512 / float(max(wh))

    def project(points):
        uvz = points @ projection.T
        if (np.abs(uvz[:, 2]) < 1e-12).any():
            raise ValueError("Undefined projection for zero-depth corners")
        return uvz[:, :2] / uvz[:, 2:] * scale

    distances = cdist(project(prediction), project(truth))
    i, j = linear_sum_assignment(distances)
    z = truth[j, 2].clip(min=1e-3)
    cost = cdist(prediction, truth)
    diameter = cdist(truth, truth).max()
    return dict(
        iou3d=iou3d(prediction, truth),
        pag_uv_px=float(distances[i, j].mean()),
        pag_depth_pct=float(100 * (np.abs(prediction[i, 2] - z) / z).mean()),
        nhd=float(
            cost[linear_sum_assignment(cost)].mean() / (diameter if diameter >= 1e-6 else 1.0)
        ),
        ce_m=float(np.linalg.norm(prediction.mean(0) - truth.mean(0))),
    )


def pag_uv(prediction, truth, K):
    """Mean distance after Hungarian matching on the 512 px reference canvas."""
    return lifting_metrics(prediction, truth, K)["pag_uv_px"]


def camera_rotations(A):
    """GT world frame up to a single global rotation, irrelevant for error norms."""
    out = [np.eye(3)]
    for a in A:
        out.append(out[-1] @ polar(a[:3, :3]).T)
    return np.stack(out)


def _sustained(movement, rotation, times_ns, reliable):
    duration = np.diff(times_ns)
    if not len(duration):
        return False
    dt = duration.astype(np.float64) / 1e9
    speed = np.linalg.norm(movement, axis=-1) / dt
    cos = (np.trace(rotation, axis1=-2, axis2=-1) - 1.0) * 0.5
    angular = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))) / dt
    moving = (
        np.isfinite(speed)
        & np.isfinite(angular)
        & ((speed >= 0.05) | ((angular >= 5.0) & reliable))
    )
    elapsed = 0
    for yes, delta in zip(moving, duration, strict=True):
        elapsed = elapsed + int(delta) if yes else 0
        # The original selection allows one nanosecond at the duration boundary.
        if elapsed >= 500_000_000 - 1:
            return True
    return False


def is_dynamic(corners, B, times_ns, reliable=True):
    """Test already paired observations, with B expressed in the earlier camera."""
    centers = corners[:-1].mean(axis=1)
    movement = np.einsum("tij,tj->ti", B[:, :3, :3], centers) + B[:, :3, 3] - centers
    return _sustained(movement, B[:, :3, :3], times_ns, reliable)


def scored_dynamic(target, obj, frames, times_ns):
    """Measure net world motion between adjacent scoring events in one visibility run."""
    frames = np.asarray(frames, dtype=np.int64)
    if len(frames) < 2:
        return False
    if not np.all(np.diff(frames) == 2):
        raise ValueError("Expected one uninterrupted chain of stride-two scoring events")
    prev, cur = frames[:-1], frames[1:]
    reliable = target["rotation_reliable"][obj] if "rotation_reliable" in target else True
    if np.ndim(reliable):
        reliable = reliable[prev] & reliable[prev + 1]
    centers = target.get("gt_corners", target["corners"])[obj, frames].mean(axis=1)
    if "camera_world" in target and "rotation_world" in target:
        cw = target["camera_world"][frames]
        world = np.einsum("tij,tj->ti", cw[:, :3, :3], centers) + cw[:, :3, 3]
        r = target["rotation_world"][obj, frames]
        movement = np.diff(world, axis=0)
        rotation = r[1:] @ r[:-1].swapaxes(1, 2)
    else:
        # Older clips store only adjacent A and B. Cancel camera motion in the
        # two-step transform. A change of basis preserves distance and angle.
        A, B = target["A"], target["B"][obj]
        camera = A[cur - 1] @ A[prev]
        both = (A[cur - 1] @ B[cur - 1]) @ (A[prev] @ B[prev])
        stationary = np.einsum("tij,tj->ti", camera[:, :3, :3], centers[:-1])
        movement = centers[1:] - stationary - camera[:, :3, 3]
        rotation = both[:, :3, :3] @ camera[:, :3, :3].swapaxes(1, 2)
    return _sustained(movement, rotation, times_ns[frames], reliable)


def score_track(pred, truth, frames, A, B, times_ns, world_R, *, parameters=None):
    """Frame-level scores and rates on consecutive pairs of scored observations."""
    prev = None
    for i, (points, t) in enumerate(zip(pred, frames, strict=True)):
        if parameters is None:
            box = from_corners(points)
        else:
            # Recovering lengths from corners can break size ties for nearly
            # symmetric objects. Use the actual decoder dimensions when saved.
            box = Cuboid(*(parameters[k][i] for k in ("center", "rotation", "size")))
            rotation_matrix(box.rotation)
            if (box.size <= 0).any() or not np.allclose(
                box.corners(), points, atol=1e-5, rtol=1e-6
            ):
                raise ValueError("Stored cuboid parameters do not match corners")
        delta = box.center - truth[t].mean(0)
        world_error = world_R[t] @ delta
        metrics = dict(iou3d=iou3d(points, truth[t]), ce_m=float(np.linalg.norm(delta)))
        if prev is not None and t == prev[0] + 2:
            s, earlier, previous_error = prev
            dt = (int(times_ns[t]) - int(times_ns[s])) / 1e9
            transport = (A[t - 1] @ B[t - 1]) @ (A[t - 2] @ B[t - 2])
            rotation = polar(transport[:3, :3]) @ earlier.rotation
            transported = Cuboid(earlier.center, rotation, earlier.size)
            metrics["cme_m_s"] = float(np.linalg.norm(world_error - previous_error) / dt)
            metrics["rme_deg_s"] = angle_deg(box.rotation.T @ align(transported, box)) / dt
        yield metrics
        prev = (t, box, world_error)


def motion_steps(valid, reset):
    """Yield (source, use GT seed, score destination) for each visible pair.

    An internal reset overwrites the previous window's endpoint with a GT
    seed. Its destination is excluded. The final endpoint of a run is kept.
    """
    if reset < 0:
        raise ValueError("Reset period cannot be negative")
    age = 0
    for t, visible in enumerate(valid):
        if not visible:
            age = 0
            continue
        start = not age or (reset > 0 and age == reset)
        age = 1 if start else age + 1
        overwritten = reset > 0 and age == reset and t + 1 < len(valid) and valid[t + 1]
        yield t, start, not overwritten


def object_rotation_error(predicted, target):
    """MOVi-F consecutive-pair B error under the benchmark's trace convention."""
    pair = np.stack([predicted, target]).astype(np.float64)
    if (
        not np.isfinite(pair).all()
        or np.max(np.abs(pair @ pair.transpose(0, 2, 1) - np.eye(3))) >= 1e-3
        or np.max(np.abs(np.linalg.det(pair) - 1)) >= 1e-3
    ):
        raise ValueError("Expected proper rotations for B")
    cosine = (np.einsum("ij,ij->", pair[0], pair[1]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
