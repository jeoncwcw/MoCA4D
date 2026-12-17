"""Small deterministic checks of the paper objectives, independent of stored weights."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from moca4d.augmentation import augment_observation
from moca4d.evaluation import Scores, evaluate_motion
from moca4d.metrics import lifting_metrics, motion_steps
from moca4d.motion_loss import loss_windows
from moca4d.objectives import motion_loss
from moca4d.star import SIGNS


def test_seeded_augmentation_is_consistent_and_leaves_cache_unchanged():
    taps = [torch.arange(49.0).reshape(1, 49, 1) for _ in range(4)]
    mask = torch.ones(1, 518, 518, dtype=torch.bool)
    data = dict(
        gt_center=torch.tensor([[1.0, 2.0, 5.0]]),
        gt_corners=torch.tensor(SIGNS[None], dtype=torch.float32)
        + torch.tensor([1.0, 2.0, 5.0]),
        gt_rotation=torch.eye(3)[None],
        K_canvas=torch.tensor([[[450.0, 0.0, 230.0], [0.0, 450.0, 256.0], [0.0, 0.0, 1.0]]]),
        boxes=torch.tensor([[0.35, 0.3, 0.7, 0.75]]),
    )
    for seed in (0, 1, 2, 3):
        cropped, valid, y = augment_observation(taps, mask, data, seed)
        draws = torch.rand(3, generator=torch.Generator().manual_seed(seed))
        scale = 0.75 + float(draws[0]) * 0.5
        sign = -1 if draws[1] < 0.5 else 1
        assert y["gt_center"][0, 0] == sign
        assert y["K_canvas"][0, 0, 2] == pytest.approx(259 + sign * scale * (230 - 259))
        assert y["K_canvas"][0, 0, 0] == pytest.approx(450 * scale)
        assert y["gt_rotation"].det().item() == pytest.approx(1)
        assert torch.equal(y["gt_corners"].mean(1), y["gt_center"])
        assert all(torch.equal(t, cropped[0]) for t in cropped)
        assert valid.dtype == torch.bool and mask.all()
        assert 0 <= y["boxes"].min() and y["boxes"].max() <= 1
    assert data["gt_center"][0, 0] == 1 and taps[0][0, -1] == 48


def test_loss_windows_and_reset_scoring():
    assert list(loss_windows([True] * 23)) == [(0, 8), (8, 8), (16, 7)]
    assert list(loss_windows([True] * 5 + [False] + [True] * 10)) == [(0, 5), (6, 8), (14, 2)]
    assert list(loss_windows([False] * 4)) == []
    steps = list(motion_steps([True] * 23, 8))
    assert [i for i, start, _ in steps if start] == [0, 8, 16]
    assert [i + 1 for i, _, keep in steps if not keep] == [8, 16]
    assert all(keep for _, _, keep in motion_steps([True] * 8, 8))
    assert all(keep for _, _, keep in motion_steps([True] * 23, 0))
    assert list(motion_steps([True, False, True], 8)) == [(0, True, True), (2, True, True)]


class Probe:
    def __init__(self):
        self.shift = torch.tensor(0.01, requires_grad=True)
        self.pivots = []

    def encode_pairs(self, *args):
        return {"flow": torch.zeros(1, 1369, 2)}

    def forward_encoded(self, ctx, b0, b1, previous_center, return_motion_aux):
        self.pivots.append(previous_center)
        n = len(previous_center)
        A = torch.eye(4).repeat(n, 1, 1)
        B = A.clone()
        B[:, 0, 3] = self.shift
        return A, B, None, {"raw_translation": B[:, :3, 3]}


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_recurrence_crosses_loss_boundaries_but_stops_at_gaps(p):
    flags = [True] * 10 + [False] + [True] * 12
    clip = SimpleNamespace(
        frames=np.arange(24),
        ids=np.array([5]),
        inputs=dict(
            boxes=np.ones((1, 24, 4)),
            valid_mask=np.ones((24, 3, 3), bool),
            pair_valid=np.array([flags]),
        ),
    )
    target = dict(
        corners=np.broadcast_to(SIGNS + [0.0, 0.0, 5.0], (1, 24, 8, 3)).copy(),
        A=np.tile(np.eye(4), (23, 1, 1)),
        B=np.tile(np.eye(4), (1, 23, 1, 1)),
    )
    model = Probe()
    value = motion_loss(
        model,
        clip,
        target,
        torch.zeros(24, 1, 1, 1),
        random.Random(0),
        "cpu",
        23,
        4,
        None,
        feedback_key=(42, 12, "fixture", False),
        self_probability=p,
    )
    assert value.isfinite() and len(model.pivots) == 22
    for i, x in enumerate(list(range(10)) + list(range(12))):
        assert model.pivots[i][0, 0].item() == pytest.approx(x * 0.01 * p, abs=1e-7)
    if p == 1:
        grad = torch.autograd.grad(model.pivots[9][0, 0], model.shift, retain_graph=True)[0]
        assert grad.item() == 9.0
    value.backward()
    assert torch.isfinite(model.shift.grad)


@pytest.mark.parametrize("reset", [0, 8])
def test_motion_evaluator_restarts_at_gaps_and_keeps_object_identity(reset):
    # A constant error of 1/8 m per transition makes every accumulated error exact.
    # The second track is invisible for two transitions, then returns.
    n, length = 2, 12
    valid = np.ones((n, length - 1), dtype=bool)
    valid[1, 3:5] = False
    corners = np.broadcast_to(SIGNS + [0, 0, 8], (n, length, 8, 3)).copy()
    corners[1, :, :, 0] += 10
    target = dict(
        corners=corners,
        B=np.tile(np.eye(4), (n, length - 1, 1, 1)),
        object_uid=np.array(["first", "second"]),
    )
    clip = SimpleNamespace(
        frames=np.arange(length),
        ids=np.arange(n),
        inputs=dict(
            boxes=np.ones((n, length, 4)), timestamp_ns=np.arange(length), pair_valid=valid
        ),
        targets=lambda _: target,
    )
    seen = []

    def transport(context, before, after, centers):
        assert len(before) == len(after) == len(centers)
        seen.append(centers[:, 0].tolist())
        delta = np.tile(np.eye(4), (len(centers), 1, 1))
        delta[:, 0, 3] = 0.125
        return delta, delta

    model = SimpleNamespace(
        device="cpu",
        frames=lambda c, cache: ((t, [t], None) for t in c.frames),
        motion=SimpleNamespace(encode_pairs=lambda *args: None),
        transport=transport,
    )
    scores = Scores("motion", "all")
    evaluate_motion(scores, model, clip, None, "movi-f", "scene", reset)
    report = scores.summarize()["datasets"]["movi-f"]
    assert seen[3] == [3 / 8] and seen[5] == [5 / 8, 10.0]
    assert seen[8][0] == (0 if reset else 1.0)
    first = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3] if reset else list(range(1, 12))
    second = [1, 2, 3, 1, 2, 3, 4, 5, 6]
    assert scores.objects["movi-f", "scene", "first"]["count"] == len(first)
    assert scores.objects["movi-f", "scene", "second"]["count"] == len(second)
    assert report["events"] == len(first) + len(second)
    assert report["recording_mean"]["mte_m"] == (np.median(first) + np.median(second)) / 16
    assert report["pooled"]["epe3d_m"] == pytest.approx(np.mean(first + second) / 8)
    assert report["pooled"]["object_re_deg"] == 0


def test_lifting_metrics_match_permuted_corners_and_native_intrinsics():
    truth = SIGNS.astype(float) + [0, 0, 6]
    native = np.array([[500, 0, 360], [0, 500, 210], [0, 0, 1]])
    prediction = truth[::-1].copy()
    prediction[:, 0] += 0.1
    result = lifting_metrics(prediction, truth, np.eye(3), (native, (720, 420)))
    assert result["pag_uv_px"] == pytest.approx(50 * (1 / 5 + 1 / 7) * 0.5 * 512 / 720)
    assert result["pag_depth_pct"] == 0
    assert result["ce_m"] == pytest.approx(0.1)
    assert result["nhd"] == pytest.approx(0.1 / np.sqrt(12))
    assert result["iou3d"] == pytest.approx(1.9 / 2.1)
