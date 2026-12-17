"""Oriented cuboid volume IoU for MOVi corner order (000,001,...,111).

Evaluation only, CPU float64. Intersect the twelve face half-spaces and take
the convex hull of their feasible triple-plane intersections. No sampling,
axis-aligned approximation, or yaw-only restriction. Requires SciPy.
"""

from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull

_TRIPLES = np.array(list(combinations(range(12), 3)))
_BITS = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])


def _box(corners):
    # MOVi edge directions x, y, z. Columns of inverse(edges) map points
    # to local unit-cube coordinates, so each coordinate lies in [0, 1].
    edges = corners[[4, 2, 1]] - corners[0]
    lengths = np.linalg.norm(edges, axis=1)
    if (lengths <= 1e-12).any():
        raise ValueError("3D IoU needs nondegenerate cuboids")
    directions = edges / lengths[:, None]
    if not np.allclose(directions @ directions.T, np.eye(3), atol=2e-4, rtol=0):
        raise ValueError("3D IoU requires orthogonal cuboid edges")
    reconstructed = corners[0] + _BITS @ edges
    if np.max(np.abs(reconstructed - corners)) > 2e-4 * lengths.max():
        raise ValueError("Invalid cuboid or corner order; expected MOVi 000..111")
    normal = np.linalg.inv(edges).T
    upper = 1 + normal @ corners[0]
    lower = -normal @ corners[0]
    normals = np.concatenate((normal, -normal))
    bounds = np.concatenate((upper, lower))
    norm = np.linalg.norm(normals, axis=1)
    return normals / norm[:, None], bounds / norm, abs(np.linalg.det(edges))


def cuboid_iou_3d(predicted, target):
    """Intersection/union in [0,1] for two finite [8,3] MOVi-order cuboids."""
    predicted, target = (
        np.asarray(predicted, dtype=np.float64),
        np.asarray(target, dtype=np.float64),
    )
    if predicted.shape != (8, 3) or target.shape != (8, 3):
        raise ValueError("3D IoU expects two [8,3] cuboids")
    if not np.isfinite(predicted).all() or not np.isfinite(target).all():
        raise ValueError("3D IoU cuboids must be finite")
    # Common normalization makes half-space tolerances independent of world
    # units and camera translation. Individual shapes keep their relative size.
    origin = (predicted.mean(0) + target.mean(0)) / 2
    scale = max(
        np.linalg.norm(np.ptp(predicted, axis=0)), np.linalg.norm(np.ptp(target, axis=0))
    )
    if scale <= 0:
        raise ValueError("3D IoU needs nondegenerate cuboids")
    predicted, target = (predicted - origin) / scale, (target - origin) / scale
    normal_p, bound_p, volume_p = _box(predicted)
    normal_t, bound_t, volume_t = _box(target)
    if np.any(
        np.minimum(predicted.max(0), target.max(0))
        <= np.maximum(predicted.min(0), target.min(0))
    ):
        return 0.0
    normals, bounds = np.concatenate((normal_p, normal_t)), np.concatenate((bound_p, bound_t))
    matrices, rhs = normals[_TRIPLES], bounds[_TRIPLES]
    nonsingular = np.abs(np.linalg.det(matrices)) > 1e-10
    vertices = np.linalg.solve(matrices[nonsingular], rhs[nonsingular, :, None])[..., 0]
    vertices = vertices[(vertices @ normals.T <= bounds + 1e-9).all(1)]
    if len(vertices) < 4 or np.linalg.matrix_rank(vertices - vertices.mean(0), tol=1e-9) < 3:
        return 0.0
    # Qhull errors propagate: a failed computation must not silently become IoU=0.
    intersection = min(float(ConvexHull(vertices).volume), volume_p, volume_t)
    return float(np.clip(intersection / (volume_p + volume_t - intersection), 0, 1))
