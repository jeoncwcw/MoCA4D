import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from moca4d.artifacts import read_manifest
from moca4d.cache import open_cache
from moca4d.data import Clip, read_arrays
from moca4d.datasets import main as convert
from moca4d.evaluation import Scores, evaluate_track
from moca4d.inference import Predictor
from moca4d.preparation import letterbox, media_clip, rigid_targets, runs
from moca4d.prepare import main as prepare
from moca4d.prepare import prepare as extract
from moca4d.render import render
from moca4d.star import Cuboid
from moca4d.weights import ensure

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "assets/hot3d"


def test_contiguous_segments():
    valid = np.array([[1, 1, 1, 0, 1, 1], [1, 1, 1, 0, 0, 0]], bool)
    links = np.ones((2, 5), bool)
    links[0, 1] = False
    assert list(runs(valid, links, 2)) == [(0, 2, [0]), (0, 3, [1]), (4, 6, [0])]


def test_letterbox_clip_and_hash(tmp_path):
    raw = tmp_path / "rgb"
    raw.mkdir()
    for t in range(3):
        Image.new("RGB", (128, 72), (t, 40, 90)).save(raw / f"{t:03d}.png")
    prompts = tmp_path / "prompts.json"
    spec = dict(
        boxes=[[[0, 0, 128, 72]] * 3], K=[[128, 0, 64], [0, 128, 36], [0, 0, 1]], fps=15
    )
    prompts.write_text(json.dumps(spec))
    dest = tmp_path / "new"
    prepare(
        ["media", str(raw), "--prompts", str(prompts), "--output", str(dest), "--keep-source"]
    )
    clip = Clip(dest)
    H, mask = letterbox(128, 72)
    np.testing.assert_array_equal(clip.inputs["valid_mask"][0], mask)
    np.testing.assert_allclose(clip.inputs["boxes"][0, 0] * 518, [0, 113, 518, 405])
    np.testing.assert_allclose(clip.inputs["K"][0], H @ spec["K"])
    assert clip.image(0).size == (518, 518)
    cache = tmp_path / "stale.pt"
    torch.save(dict(clip_key=clip.cache_key()), cache)
    Image.new("RGB", (518, 518)).save(clip.path(0))
    with pytest.raises(ValueError, match="different clip"):
        open_cache(clip, cache)
    with pytest.raises(FileExistsError):
        media_clip([], spec, dest)


def test_invalid_input_is_atomic(tmp_path):
    x = np.zeros((32, 32, 3), np.uint8)
    spec = dict(K=np.eye(3), boxes=[[[1, 1, 4, 4]] * 2], timestamp_ns=[100, 100])
    dest = tmp_path / "bad"
    with pytest.raises(ValueError):
        media_clip([x, x], spec, dest)
    assert not dest.exists()
    with pytest.raises(ValueError):
        media_clip([x], spec, dest)
    assert not dest.exists()


def test_real_clip_round_trip_and_recording_split(tmp_path):
    clip = Clip(EXAMPLE)
    x, y = clip.inputs, clip.targets()
    n, t = len(clip.ids), len(clip.frames)
    world = [np.eye(4)]
    for a in y["A"]:
        world.append(world[-1] @ np.linalg.inv(a))
    derived = rigid_targets(y["corners"], world)
    for field in ("A", "B", "corners", "gt_center", "gt_dims", "gt_rotation", "gt_corners"):
        np.testing.assert_allclose(y[field], derived[field], atol=1e-6)
    common = tmp_path / "record"
    common.mkdir()
    np.savez_compressed(
        common / "annotations.npz",
        K=x["K"],
        timestamps_ns=x["timestamp_ns"],
        boxes=x["boxes"],
        valid_masks=x["valid_mask"],
        calibration_indices=np.arange(t),
        observation_valid=np.ones((n, t), bool),
        dynamic_pair_valid=np.ones((n, t - 1), bool),
        clip_ids=[0, 0, 0, 0, 1, 1, 1],
        A=y["A"],
        B=y["B"],
        corners=y["corners"],
        box_center_camera=y["gt_center"],
        observation_dims_wlh=y["gt_dims"][..., [0, 2, 1]],
        observation_rotation_camera=y["gt_rotation"],
        observation_corners_camera=y["gt_corners"],
    )
    with tarfile.open(common / "rgb.tar", "w") as tar:
        for i, f in enumerate(clip.frames):
            tar.add(clip.path(f), arcname=f"{i:06d}.jpg")
    with pytest.raises(ValueError, match="boundary"):
        extract(common, tmp_path / "gap", [0], 2, 4)
    out = tmp_path / "out"
    convert(
        ["recording", str(common), "--name", "hot3d", "--split", "val", "--output", str(out)]
    )
    rows = read_manifest(out / "manifest.json")
    assert [v["frames"] for v in rows] == [4, 3]
    result = Clip(rows[0]["clip"])
    np.testing.assert_array_equal(result.targets()["B"], y["B"][:, :3])
    assert result.path(0).read_bytes() == clip.path(30).read_bytes()


def test_archive_history_scoring_and_integrity(tmp_path):
    clip = Clip(EXAMPLE)
    saved = read_arrays(EXAMPLE / "paper_predictions.npz")
    metrics = Scores("tracking", "all")
    evaluate_track(metrics, clip, saved, "hot3d", "carton", True)
    group = metrics.summarize()["datasets"]["hot3d"]
    assert (group["events"], group["motion_pairs"]) == (12, 9)
    assert group["recording_mean"]["ce_m"] == pytest.approx(0.01857543768)
    assert group["recording_mean"]["iou3d"] == pytest.approx(0.54957199, abs=1e-6)
    assert group["recording_mean"]["cme_m_s"] == pytest.approx(0.049943086)
    assert group["recording_mean"]["rme_deg_s"] == pytest.approx(33.84457, abs=1e-4)
    with pytest.raises(ValueError, match="Repeated"):
        evaluate_track(metrics, clip, saved, "hot3d", "carton", True)
    cold = Scores("tracking", "all")
    evaluate_track(cold, clip, saved, "hot3d", "carton")
    one = cold.summarize()["datasets"]["hot3d"]
    assert one["events"] == 3 and one["recording_mean"]["rme_deg_s"] is None
    with pytest.raises(ValueError, match="IDs"):
        evaluate_track(cold, clip, dict(saved, object_id=clip.ids[::-1]), "hot3d", "carton")
    with pytest.raises(ValueError, match="Missing predictions"):
        evaluate_track(cold, clip, dict(saved, frame=saved["frame"][:-1]), "hot3d", "carton")
    render(clip, saved, tmp_path / "sheet.png")
    with Image.open(tmp_path / "sheet.png") as image:
        assert image.size == (2084, 518)


def test_macro_averages_objects_then_recordings():
    scores = Scores("tracking", "all")
    for rec, identifier, values in [("a", 1, [1, 3, 5]), ("a", 2, [5]), ("b", 1, [8])]:
        obj = scores.register("data", rec, identifier, [0, 1])
        for val in values:
            scores.add(obj, dict(ce_m=val))
    result = scores.summarize()["datasets"]["data"]
    assert result["recording_mean"]["ce_m"] == 6.0
    assert result["pooled"]["ce_m"] == pytest.approx(22 / 5)


def test_weights_are_verified_before_commit(tmp_path):
    path = tmp_path / "weights"

    def bad(name, dest):
        dest.write_bytes(b"damaged")

    with pytest.raises(ValueError, match="SHA-256"):
        ensure(tmp_path, {"weights": "0" * 64}, bad)
    assert not path.exists()


class ConstantPredictor(Predictor):
    def __init__(self):
        self.device = "cpu"
        self.motion = self
        self.calls = []

    def frames(self, clip, cache_path=None):
        for i in range(len(clip.frames)):
            yield i, [None], None

    def observe(self, taps, boxes, mask, intrinsics):
        return [Cuboid(np.array([0.0, 0.0, 5.0]), np.eye(3), np.ones(3)) for _ in boxes]

    def encode_pairs(self, *args):
        return {"A": torch.eye(4)[None]}

    def transport(self, ctx, prev_box, box, centers):
        self.calls.append(len(centers))
        b = np.broadcast_to(np.eye(4), (len(centers), 4, 4)).copy()
        b[:, 0, 3] = 0.1
        return b, b


def test_default_is_star_and_dense_is_only_a_view():
    clip = Clip(EXAMPLE)
    m = ConstantPredictor()
    sparse = m.track(clip)
    assert sparse["method"] == "star" and sparse["frame"].tolist() == [36]
    assert m.calls[-1] == 3
    dense = m.track(clip, dense=True)
    np.testing.assert_array_equal(sparse["corners"], dense["corners"][:, dense["score_mask"]])
    m.calls.clear()
    kf = m.track(clip, method="dynamic-kf-size", dense=True)
    assert set(m.calls) == {1}
    assert not np.allclose(kf["corners"], dense["corners"])
    cam = m.track(clip, method="camera-only", dense=True)
    np.testing.assert_allclose(cam["B"], np.broadcast_to(np.eye(4), cam["B"].shape))
