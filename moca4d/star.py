"""Recursive four-observation Star fusion in current camera coordinates."""

from collections import deque
from dataclasses import dataclass
from itertools import permutations, product

import numpy as np

SIGNS = np.array(list(product((-1, 1), repeat=3)))
GAUGES = np.array(
    [
        q
        for p in permutations(range(3))
        for sign in SIGNS
        if np.linalg.det(q := np.eye(3)[:, p] * sign) > 0
    ]
)
AXES = np.abs(GAUGES).argmax(axis=1)


@dataclass
class Cuboid:
    center: np.ndarray
    rotation: np.ndarray
    size: np.ndarray  # lengths on local x, y, z axes, in meters

    def corners(self):
        return (SIGNS * self.size / 2) @ self.rotation.T + self.center


def polar(matrix):
    u, _, vt = np.linalg.svd(matrix)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return u @ vt


def rotation_matrix(r):
    if (
        not np.isfinite(r).all()
        or np.linalg.det(r) <= 0
        or np.linalg.norm(r.T @ r - np.eye(3)) > 0.005
    ):
        raise ValueError("Invalid rotation")
    return polar(r)


def align(box, current):
    rotation = rotation_matrix(box.rotation)
    reference = rotation_matrix(current.rotation)
    costs = np.sum(np.log(box.size[AXES] / current.size) ** 2, axis=1)
    indices = np.flatnonzero(costs <= costs.min() + 1e-12)
    options = rotation @ GAUGES[indices]
    # Maximizing the trace minimizes the geodesic angle to the reference.
    return options[np.argmax(np.trace(reference.T @ options, axis1=1, axis2=2))]


def fuse(boxes):
    """Fuse three transported states (oldest first) and the current observation."""
    if len(boxes) != 4:
        raise ValueError("Star requires four cuboids")
    current = boxes[-1]
    for box in boxes:
        if (
            not np.isfinite(box.center).all()
            or box.center[2] <= 0
            or not np.isfinite(box.size).all()
            or np.any(box.size <= 0)
        ):
            raise ValueError("Invalid candidate")
    ray = current.center / current.center[2]
    past = np.average([b.center for b in boxes[:3]], axis=0, weights=[1, 2, 4])
    z = (0.25 * current.center[2] + 0.5 * (past @ ray) / (ray @ ray)) / 0.75
    rotations = np.stack([align(b, current) for b in boxes])
    u, singular, vt = np.linalg.svd(rotations.mean(axis=0))
    if singular[1] < 1e-8 or (np.linalg.det(u @ vt) < 0 and singular[1] - singular[2] < 1e-8):
        raise ValueError("Ambiguous cuboid rotation")
    rotation = polar(0.25 * rotations[-1] + rotations[:3].mean(axis=0))
    return Cuboid(ray * max(1e-6, z), rotation, current.size.copy())


class StarTrack:
    """One uninterrupted object track. Start a new instance after a gap."""

    def __init__(self):
        self.history = deque()
        self.t = -1
        self.fallback = False

    def step(self, observation, motion):
        """motion(centers) returns one A @ B matrix per surviving history state."""
        self.t += 1
        self.fallback = False
        while self.history and self.t - self.history[0][0] > 6:
            self.history.popleft()
        if self.history:
            live = [
                b for _, b in self.history if np.isfinite(b.center).all() and b.center[2] > 0
            ]
            if live:
                matrices = motion(np.stack([b.center for b in live]))
                if len(matrices) != len(live):
                    raise ValueError("Expected one transform per candidate")
                for box, matrix in zip(live, matrices):
                    try:
                        box.rotation = rotation_matrix(matrix[:3, :3]) @ rotation_matrix(
                            box.rotation
                        )
                        box.center = matrix[:3, :3] @ box.center + matrix[:3, 3]
                    except (ValueError, np.linalg.LinAlgError):
                        box.center = np.full(3, np.nan)
        if self.t % 2:
            if observation is not None:
                raise ValueError("Observations arrive every second frame")
            return None
        if observation is None:
            raise ValueError("Missing scheduled observation")
        rotation_matrix(observation.rotation)
        if (
            not np.isfinite(observation.center).all()
            or observation.center[2] <= 0
            or not np.isfinite(observation.size).all()
            or np.any(observation.size <= 0)
        ):
            raise ValueError("Invalid current observation")
        self.history.append((self.t, observation))
        if len(self.history) < 4:
            return None
        try:
            result = fuse([b for _, b in self.history])
        except (ValueError, np.linalg.LinAlgError):
            self.fallback = True
            result = observation
        self.history[-1] = (
            self.t,
            Cuboid(result.center.copy(), result.rotation.copy(), result.size.copy()),
        )
        return result


def from_corners(points, *, tolerance=1e-4):
    """Decode binary-ordered corners with right-handed local axes (edges 04, 02, 01)."""
    v = np.asarray(points, dtype=np.float64)
    if v.shape != (8, 3) or not np.isfinite(v).all():
        raise ValueError("Expected finite [8,3] corners")
    axes = (v[[4, 2, 1]] - v[0]).T
    dims = np.linalg.norm(axes, axis=0)
    if (dims < 1e-8).any():
        raise ValueError("Degenerate cuboid edge")
    result = Cuboid(v.mean(0), polar(axes / dims[None, :]), dims)
    if not np.allclose(result.corners(), v, atol=tolerance, rtol=1e-5):
        raise ValueError("Expected a rigid cuboid in binary corner order")
    return result
