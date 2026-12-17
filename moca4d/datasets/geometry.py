"""Column-vector SE(3), metres, OpenCV camera axes; object-first arrays."""

import itertools

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def pose_wxyz(translation, quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    t = np.asarray(translation, dtype=np.float64)
    if (
        q.shape[-1] != 4
        or t.shape[-1] != 3
        or not np.isfinite(q).all()
        or not np.isfinite(t).all()
    ):
        raise ValueError("Nonfinite/malformed pose")
    result = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4)).copy()
    result[..., :3, :3] = (
        Rotation.from_quat(q[..., [1, 2, 3, 0]].reshape(-1, 4))
        .as_matrix()
        .reshape(q.shape[:-1] + (3, 3))
    )
    result[..., :3, 3] = t
    return result


def invert(pose):
    pose = np.asarray(pose)
    result = np.broadcast_to(np.eye(4), pose.shape).copy()
    result[..., :3, :3] = pose[..., :3, :3].swapaxes(-1, -2)
    result[..., :3, 3] = -np.einsum("...ij,...j->...i", result[..., :3, :3], pose[..., :3, 3])
    return result


def transform(pose, points):
    return np.einsum("...ij,...kj->...ki", pose[..., :3, :3], points) + pose[..., None, :3, 3]


def cuboid_corners(bounds):
    """MOVi-F's 000,001,010,011,100,101,110,111 order, not Omni3D order."""
    bounds = np.asarray(bounds, dtype=np.float64)
    if (
        bounds.shape != (2, 3)
        or not np.isfinite(bounds).all()
        or np.any(bounds[1] <= bounds[0])
    ):
        raise ValueError("Invalid local cuboid bounds")
    bits = np.asarray(list(itertools.product((0, 1), repeat=3)))
    return bounds[0] + bits * (bounds[1] - bounds[0])


def interpolate_poses(times_ns, poses, query_ns, max_gap_ns=50_000_000):
    """SLERP + linear translation, no extrapolation. -1 means constant pose."""
    times = np.asarray(times_ns, dtype=np.int64)
    poses = np.asarray(poses, dtype=np.float64)
    query = np.asarray(query_ns, dtype=np.int64)
    if len(times) == 1 and times[0] == -1:
        return (
            np.repeat(poses, len(query), axis=0),
            np.ones(len(query), bool),
            np.zeros(len(query), np.int64),
        )
    order = np.argsort(times, kind="stable")
    times, poses = times[order], poses[order]
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("A dynamic pose trajectory needs strictly increasing timestamps")
    hi = np.searchsorted(times, query, side="left").clip(1, len(times) - 1)
    lo = hi - 1
    exact_hi = times[hi] == query
    exact_lo = times[lo] == query
    gap = times[hi] - times[lo]
    valid = (
        (query >= times[0]) & (query <= times[-1]) & ((gap <= max_gap_ns) | exact_hi | exact_lo)
    )
    delta = np.minimum(np.abs(query - times[lo]), np.abs(query - times[hi]))
    seconds = (times - times[0]).astype(np.float64) / 1e9
    qs = (query.clip(times[0], times[-1]) - times[0]).astype(np.float64) / 1e9
    output = np.repeat(np.eye(4)[None], len(query), axis=0)
    output[:, :3, :3] = Slerp(seconds, Rotation.from_matrix(poses[:, :3, :3]))(qs).as_matrix()
    alpha = (query.clip(times[0], times[-1]) - times[lo]) / gap
    output[:, :3, 3] = (
        poses[lo, :3, 3] * (1 - alpha[:, None]) + poses[hi, :3, 3] * alpha[:, None]
    )
    output[~valid] = np.nan
    return output, valid, delta


def angle_deg(rotations):
    """Stable vectorized SO(3) angle, including pi; supports NaN masks."""
    r = rotations
    v = np.stack(
        (r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]),
        -1,
    )
    sine = np.linalg.norm(v, axis=-1) / 2
    cosine = (np.trace(r, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arctan2(sine, cosine))


def annotations(camera_world, object_world, local_bounds, pose_valid, observed, timestamps_ns):
    """C=T_world_camera, O=T_world_object; X[t+1]=A[t] B[t] X[t]."""
    c = np.asarray(camera_world, np.float64)
    o = np.asarray(object_world, np.float64)  # [objects,frames,4,4]
    local = np.stack([cuboid_corners(b) for b in local_bounds])
    camera_from_world = invert(c)
    m = camera_from_world[None] @ o
    corners = transform(m, local[:, None])
    centers = corners.mean(axis=-2)
    world_corners = transform(o, local[:, None])
    world_centers = world_corners.mean(axis=-2)
    a = camera_from_world[1:] @ c[:-1]
    b = invert(a)[None] @ m[:, 1:] @ invert(m[:, :-1])
    ab = a[None] @ b
    transported = transform(ab, corners[:, :-1])
    pair_pose = pose_valid[:, :-1] & pose_valid[:, 1:]
    dt_ns = np.diff(timestamps_ns)
    if np.any(dt_ns <= 0):
        raise ValueError("RGB timestamps must be strictly increasing")
    # Preserve frame chronology. A missing RGB interval starts a new segment.
    temporal_adjacent = dt_ns <= 1.5 * np.median(dt_ns)
    pair_valid = pair_pose & observed[:, :-1] & observed[:, 1:] & temporal_adjacent[None]
    errors = np.max(np.abs(transported - corners[:, 1:]), axis=(-2, -1))
    if pair_pose.any() and np.nanmax(errors[pair_pose]) > 2e-6:
        raise ValueError("GT A/B transport does not recover the next cuboid")
    physical_d = (
        np.einsum("otij,otj->oti", b[..., :3, :3], centers[:, :-1])
        + b[..., :3, 3]
        - centers[:, :-1]
    )
    reconstituted = (
        np.einsum("otij,otj->oti", np.eye(3) - b[..., :3, :3], centers[:, :-1]) + physical_d
    )
    if pair_pose.any() and np.nanmax(np.abs(reconstituted - b[..., :3, 3])[pair_pose]) > 2e-6:
        raise ValueError("Centered B translation is inconsistent")
    b_rotation = angle_deg(b[..., :3, :3])
    world_step = np.linalg.norm(np.diff(world_centers, axis=1), axis=-1)
    b[~pair_pose] = np.nan
    return dict(
        A=a,
        B=b,
        corners=corners,
        centers=centers,
        object_pose_camera=m,
        local_corners=local,
        world_centers=world_centers,
        pair_valid=pair_valid,
        pair_pose_valid=pair_pose,
        temporal_adjacent=temporal_adjacent,
        B_displacement=physical_d,
        B_rotation_deg=b_rotation,
        object_world_step_m=world_step,
        dt_ns=dt_ns,
        gt_transport_error_m=errors,
    )
