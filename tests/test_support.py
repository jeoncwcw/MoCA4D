"""Regression tests for the scored support, geometry and aggregation."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from moca4d.evaluation import Scores, evaluate_track
from moca4d.metrics import scored_dynamic
from moca4d.preparation import rigid_targets
from moca4d.prepare import rotation_reliable
from moca4d.star import SIGNS


def trajectory(x, degrees=0.0, reliable=True, moving_camera=True):
    n = len(x)
    r = Rotation.from_euler("z", np.arange(n)[:, None] * degrees, degrees=True).as_matrix()
    world = (SIGNS * [0.4, 0.2, 0.1]) @ r.transpose(0, 2, 1)
    world += np.stack((x, np.zeros(n), np.full(n, 4.0)), 1)[:, None]
    cam = np.tile(np.eye(4), (n, 1, 1))
    if moving_camera:
        cam[:, :3, :3] = Rotation.from_euler("y", np.arange(n)[:, None] * 0.01).as_matrix()
        cam[:, 0, 3] = np.arange(n) * 0.02
    corners = (world - cam[:, None, :3, 3]) @ cam[:, :3, :3]
    y = rigid_targets(corners[None], cam, rotation_reliable=np.array([reliable]))
    y["object_uid"] = np.array(["track"])
    return y


@pytest.mark.parametrize("legacy", [False, True])
def test_motion_between_scored_events(legacy):
    times = np.arange(19) * 50_000_000
    frames = np.arange(6, len(times), 2)

    def check(x, deg=0.0, reliable=True, indices=frames):
        target = trajectory(x, deg, reliable)
        if legacy:
            del target["camera_world"], target["rotation_world"]
        return scored_dynamic(target, 0, indices, times)

    assert not check(np.minimum(np.arange(19), 6) * 0.1)
    assert not check(np.arange(19) % 2 * 0.1)
    assert not check(np.zeros(19))
    assert check(np.arange(19) * 0.01, indices=frames[:6])
    assert not check(np.arange(19) * 0.01, indices=frames[:5])
    assert check(np.zeros(19), 1.0)
    assert not check(np.zeros(19), 1.0, False)
    with pytest.raises(ValueError, match="uninterrupted"):
        check(np.arange(19), indices=[6, 8, 12, 14, 16])


def test_rotation_symmetry():
    assert rotation_reliable({})
    assert not rotation_reliable({"rotational_symmetry": {"axes": [2]}})
    assert not rotation_reliable({"model_info": {"symmetries_continuous": [{}]}})
    assert not rotation_reliable({"model_info": {"symmetries_discrete": [[]]}})


def test_shared_uid_over_disjoint_clips():
    scores = Scores("tracking", "dynamic")
    frames = np.arange(17)
    for i, displacement in enumerate((0.0, 0.01)):
        target = trajectory(frames * displacement)
        clip = SimpleNamespace(
            frames=frames,
            ids=np.array([11 + i]),
            inputs={"timestamp_ns": (frames + i * 20) * 50_000_000},
            targets=lambda branch, y=target: y,
        )
        chosen = frames[6::2]
        pred = dict(object_id=clip.ids, frame=chosen, corners=target["corners"][:, chosen])
        evaluate_track(scores, clip, pred, "test", "recording")
        if i == 0:
            assert not scores.dynamic
    report = scores.summarize()["datasets"]["test"]
    assert (report["objects"], report["events"], report["motion_pairs"]) == (1, 12, 10)
    assert report["recording_mean"]["iou3d"] == pytest.approx(1.0)


def test_saved_dimensions_disambiguate_symmetric_boxes():
    frames = np.arange(9)
    target = trajectory(np.zeros(len(frames)), moving_camera=False)
    clip = SimpleNamespace(
        frames=frames,
        ids=np.array([1]),
        inputs={"timestamp_ns": frames * 50_000_000},
        targets=lambda _: target,
    )
    # An unrounded square admits either axis assignment. Slight perturbations in
    # corner space must not change the decision when original sizes are available.
    r = Rotation.from_euler("x", [[0.0], [90.0]], degrees=True).as_matrix()[None]
    size = np.array([[[0.35, 0.31, 0.23], [0.32, 0.25, 0.25]]])
    center = np.array([[[0.0, 0.0, 4.0], [0.0, 0.0, 4.0]]])
    rounded = size.copy()
    rounded[0, 1, 1] += 1e-8
    points = (SIGNS * rounded[:, :, None] / 2) @ r.swapaxes(-2, -1) + center[:, :, None]
    pred = dict(
        object_id=clip.ids,
        frame=frames[6::2],
        corners=points,
        rotation=r,
        size=size,
        center=center,
    )
    scores = Scores("tracking", "all")
    evaluate_track(scores, clip, pred, "test", "test")
    assert scores.summarize()["datasets"]["test"]["recording_mean"]["rme_deg_s"] < 1e-8
    with pytest.raises(ValueError, match="do not match"):
        evaluate_track(
            Scores("tracking", "all"), clip, dict(pred, size=size * 2), "test", "test"
        )
