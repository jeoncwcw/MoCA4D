"""Small analytic cases for Star, symmetry, camera compensation and motion scoring."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from moca4d.filters import DynamicKF
from moca4d.metrics import camera_rotations, iou3d, is_dynamic, pag_uv, score_track
from moca4d.preparation import rigid_targets
from moca4d.star import AXES, GAUGES, Cuboid, StarTrack, align, from_corners, fuse

ROOT = Path(__file__).resolve().parents[1]


def box(x=0.0, z=4.0):
    return Cuboid(np.array([x, 0.0, z]), np.eye(3), np.array([2.0, 1.0, 0.5]))


def test_published_star_examples():
    examples = json.loads((ROOT / "assets/star_examples.json").read_text())
    assert len(examples) == 5
    for row in examples:
        boxes = [
            Cuboid(*map(np.asarray, v))
            for v in zip(
                row["candidate_center"],
                row["candidate_rotation"],
                row["observation_size"],
                strict=True,
            )
        ]
        result = fuse(boxes)
        np.testing.assert_allclose(result.center, row["center"], atol=1e-7, rtol=0)
        np.testing.assert_allclose(result.rotation, row["rotation"], atol=1e-7, rtol=0)


def test_history_recursion_and_no_future_input():
    track = StarTrack()
    seen = []

    def move(centers):
        seen.append(centers.copy())
        transform = np.eye(4)
        transform[2, 3] = 0.1
        return np.broadcast_to(transform, (len(centers), 4, 4))

    outputs = []
    for t in range(9):
        current = track.step(box() if t % 2 == 0 else None, move)
        if current is not None:
            outputs.append((t, current))
    assert [t for t, _ in outputs] == [6, 8]
    assert [len(v) for v in seen] == [1, 1, 2, 2, 3, 3, 3, 3]
    assert outputs[0][1].center[2] > 4
    np.testing.assert_allclose(seen[6][-1], outputs[0][1].center)
    np.testing.assert_allclose(outputs[0][1].size, box().size)


def test_fallback_is_preserved():
    track = StarTrack()

    def broken(centers):
        return np.zeros((len(centers), 4, 4))

    for i in range(7):
        result = track.step(box() if not i % 2 else None, broken)
    assert track.fallback
    np.testing.assert_array_equal(result.corners(), box().corners())


def test_box_symmetries_and_iou():
    cub = box()
    assert len(GAUGES) == 24
    for R, ind in zip(GAUGES, AXES, strict=True):
        other = Cuboid(cub.center, R, cub.size[ind])
        np.testing.assert_allclose(align(other, cub), cub.rotation)
        assert iou3d(other.corners(), cub.corners()) == pytest.approx(1.0)
    cube = Cuboid(np.zeros(3), np.eye(3), np.ones(3) * 2).corners()
    assert iou3d(cube, cube + [1, 0, 0]) == pytest.approx(1 / 3)
    assert iou3d(cube, cube + [3, 0, 0]) == 0
    assert iou3d(cube, cube * 0.5) == pytest.approx(0.125)
    R = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    assert iou3d(cube, cube @ R) == pytest.approx(2**-0.5)
    assert iou3d(cube + 9, cube @ R + 9) == pytest.approx(2**-0.5)
    assert pag_uv(cub.corners()[::-1], cub.corners(), np.eye(3)) == pytest.approx(0)
    with pytest.raises(ValueError):
        from_corners(cube[[0, 2, 1, 3, 4, 5, 6, 7]])


def test_dynamic_filter_conditioning_and_size():
    K = np.array([[250, 0, 259], [0, 250, 259], [0, 0, 1.0]])
    f = DynamicKF(box(), K)
    m = np.eye(4)
    m[0, 3] = 0.2
    assert f.step(m, None) == 0.0
    np.testing.assert_allclose(f.cur.center, [0.2, 0, 4], atol=1e-8)
    measured = box(x=0.6)
    measured.size *= 1.2
    gain = f.step(m, measured, K)
    assert 0 < gain < 1 and 0.4 < f.cur.center[0] < 0.6
    assert np.all((box().size < f.cur.size) & (f.cur.size < measured.size))


def test_camera_compensation_and_rotation_rate():
    times = np.arange(5) * 100_000_000
    C = np.broadcast_to(np.eye(4), (5, 4, 4)).copy()
    C[:, :3, :3] = Rotation.from_euler("y", np.arange(5)[:, None] * 0.1).as_matrix()
    C[:, 0, 3] = np.arange(5) * 0.02
    truth = (box().corners()[None] - C[:, None, :3, 3]) @ C[:, :3, :3]
    y = rigid_targets(truth[None], C)
    moving = is_dynamic(truth, y["B"][0], times)
    assert not moving
    pred = (box().corners()[None] + [0.5, 0, 0] - C[:, None, :3, 3]) @ C[:, :3, :3]
    rows = list(
        score_track(
            pred[::2], truth, [0, 2, 4], y["A"], y["B"][0], times, camera_rotations(y["A"])
        )
    )
    assert len(rows) == 3
    assert "cme_m_s" not in rows[0]
    assert rows[1]["ce_m"] == pytest.approx(0.5)
    assert rows[1]["cme_m_s"] < 1e-8 and rows[2]["rme_deg_s"] < 1e-8


def test_dynamic_duration_and_symmetry_gate():
    c = np.stack([box().corners()] * 8)
    timestamps = np.arange(8, dtype=np.int64) * 100_000_000
    b = np.broadcast_to(np.eye(4), (7, 4, 4)).copy()
    b[:4, 0, 3] = 0.01
    b[5:, 0, 3] = 0.01
    assert not is_dynamic(c, b, timestamps)
    b[4, 0, 3] = 0.01
    assert is_dynamic(c, b, timestamps)
    b[:, 0, 3] = 0
    b[:, :3, :3] = Rotation.from_euler("z", 0.1).as_matrix()
    assert is_dynamic(c, b, timestamps)
    assert not is_dynamic(c, b, timestamps, False)
