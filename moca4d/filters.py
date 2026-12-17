"""Experimental Dynamic KF + size used only when explicitly selected."""

import numpy as np
from scipy.spatial.transform import Rotation

from .star import AXES, GAUGES, Cuboid, polar


def xform(z, m):
    return Cuboid(m[:3, :3] @ z.center + m[:3, 3], polar(m[:3, :3] @ z.rotation), z.size.copy())


def turn(r0, r1, g):
    # Right-invariant small-angle correction expressed in the local frame.
    rv = Rotation.from_matrix(r0.T @ r1).as_rotvec()
    return r0 @ Rotation.from_rotvec(g * rv).as_matrix()


def equivalent(measurement, prior):
    # Jointly re-index lengths and axes. Do not interpret an axis flip as a turn.
    Rs = measurement.rotation @ GAUGES
    sizes = measurement.size[AXES]
    tr = np.einsum("ij,kij->k", prior.rotation, Rs)
    ang = np.arccos(np.clip((tr - 1) / 2, -1, 1))
    cost = (ang / 0.40) ** 2 + np.sum((np.log(sizes / prior.size) / 0.28) ** 2, axis=1)
    j = cost.argmin()
    return Rs[j], sizes[j]


class DynamicKF:
    """Independent error-state blocks for bearing, depth, apparent extents and SO(3).
    Each state is predicted from the learned transition on its own cuboid.
    A small residual velocity state compensates systematic transport error.
    """

    def __init__(self, cub, K):
        self.cur = cub
        self.set_intrinsics(K)
        self.qz = 1 / 24
        self.qs = 1 / 50
        self.qr = 1 / 24
        self.P = np.repeat(np.eye(2)[None], 3, axis=0)
        self.P[:, 1, 1] = [0.10, 0.10, 0.012]
        self.bias = np.zeros(3)
        self.rs = 1.0
        self.ss = 1.0

    def set_intrinsics(self, K):
        self.K = K
        self.inv = np.linalg.inv(K)

    def proj(self, c):
        if not np.isfinite(c).all() or c[2] <= 0:
            raise ValueError("Dynamic KF requires a finite center at positive depth")
        v = self.K @ c
        return np.r_[v[:2] / v[2], np.log(v[2])]

    def step(self, m, obs, K=None):
        if K is not None:
            self.set_intrinsics(K)
        pre = xform(self.cur, m)
        dt = 1.0
        # Pixel coordinates and log-depth. P is in units of the measurement variance.
        x = self.proj(pre.center) + self.bias * dt
        f = np.array([[1, dt], [0, 0.89**dt]])
        self.bias *= 0.89**dt
        self.P = f @ self.P @ f.T
        self.P[:, 0, 0] += np.array([0.055, 0.055, self.qz / 2]) * dt
        self.P[:, 1, 1] += np.array([0.013, 0.013, 0.0028]) * dt
        g = 0.0
        r = pre.rotation
        size = pre.size
        if obs is not None:
            observed = self.proj(obs.center)
            for j in range(3):
                P = self.P[j]
                innovation = observed[j] - x[j]
                k = P[:, 0] / (P[0, 0] + 1.0)
                x[j] += k[0] * innovation
                self.bias[j] += k[1] * innovation
                self.P[j] = P - np.outer(k, P[0])
                if j == 2:
                    g = k[0]
            rot, d = equivalent(obs, pre)
            var = self.rs + self.qr * dt
            kr = var / (1 + var)
            self.rs = (1 - kr) * var
            r = turn(pre.rotation, rot, kr)
            # Measurement = log(L / z_obs). Predict with the propagated depth.
            var = self.ss + self.qs * dt
            ks = var / (1 + var)
            self.ss = (1 - ks) * var
            shape = (1 - ks) * np.log(pre.size / pre.center[2]) + ks * np.log(d / obs.center[2])
            size = np.exp(shape + x[2])
        center = (self.inv @ np.r_[x[:2], 1]) * np.exp(x[2])
        self.cur = Cuboid(center, r, size)
        return g
