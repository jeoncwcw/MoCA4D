"""Single rigid-object HOI4D recording with synchronized Redwood poses and masks."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ..data import validate_pose
from ..star import SIGNS, polar
from .prompts import tight


def trajectory(path):
    lines = [s for s in path.read_text().splitlines() if s.strip()]
    if not lines or len(lines) % 5:
        raise ValueError("Malformed Redwood camera log")
    out = []
    for t in range(len(lines) // 5):
        if list(map(int, lines[5 * t].split())) != [t, t, t + 1]:
            raise ValueError("Unexpected camera frame order")
        m = np.array([list(map(float, s.split())) for s in lines[5 * t + 1 : 5 * t + 5]])
        validate_pose(m)
        m[:3, :3] = polar(m[:3, :3])
        out.append(m)
    return np.stack(out)


def convert(writer, source):
    args = writer.args
    labels = args.labels or source
    poses = {int(x.stem): x for x in (labels / "objpose").glob("*.json")}
    cameras = trajectory(labels / "3Dseg" / "output.log")
    K = np.load(args.intrinsics, allow_pickle=False)
    video = cv2.VideoCapture(str(source / "align_rgb" / "image.mp4"))
    if not video.isOpened():
        raise ValueError("Cannot open align_rgb/image.mp4")
    try:
        with TemporaryDirectory(dir=writer.root) as tmp:
            decode(writer, source, labels, poses, cameras, K, video, Path(tmp))
    finally:
        video.release()


def decode(writer, source, labels, poses, cameras, K, video, tmp):
    n = len(cameras)
    if (
        abs(video.get(cv2.CAP_PROP_FPS) - 15) > 1e-3
        or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != n
    ):
        raise ValueError("Expected synchronized 15 Hz RGB and camera poses")
    h, w = (int(video.get(k)) for k in (cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_WIDTH))
    scale = 518 / max(w, h)
    H = np.array(
        [
            [scale, 0, (518 - w * scale + scale - 1) / 2],
            [0, scale, (518 - h * scale + scale - 1) / 2],
            [0, 0, 1.0],
        ]
    )
    valid = (
        cv2.warpAffine(np.ones((h, w), np.uint8), H[:2], (518, 518), flags=cv2.INTER_NEAREST)
        > 0
    )
    boxes = np.full((1, n, 4), np.nan)
    corners = np.full((1, n, 8, 3), np.nan)
    times = np.empty(n, np.int64)
    uid, size = None, None
    for t in range(n):
        ok, bgr = video.read()
        if not ok:
            raise ValueError(f"Failed RGB decode at {t}")
        times[t] = round(video.get(cv2.CAP_PROP_POS_MSEC) * 1e6)
        candidates = [labels / "2Dseg" / d / f"{t:05d}.png" for d in ("mask", "shift_mask")]
        found = [p for p in candidates if p.exists()]
        if t not in poses or not found:
            continue
        if len(found) != 1:
            raise ValueError(f"Ambiguous mask at frame {t}")
        rec = json.loads(poses[t].read_text(encoding="utf8"))
        objs = rec.get("dataList", rec.get("objects", []))
        if not objs:
            continue
        if len(objs) != 1:
            raise ValueError("Select a single rigid-object HOI4D sequence")
        obj = objs[0]
        if uid is not None and uid != obj["id"]:
            raise ValueError("Object identity changed")
        uid = obj["id"]
        dims = np.array([obj["dimensions"][k] for k in ("length", "width", "height")], float)
        if size is not None and not np.allclose(size, dims, atol=1e-6):
            raise ValueError("Expected fixed object dimensions")
        size = dims
        r = Rotation.from_euler("XYZ", [obj["rotation"][k] for k in "xyz"]).as_matrix()
        center = np.array([obj["center"][k] for k in "xyz"])
        corners[0, t] = (SIGNS * size / 2) @ r.T + center
        png = cv2.imread(str(found[0]))
        if png is None or png.shape != bgr.shape:
            raise ValueError("Segmentation and RGB dimensions differ")
        mask = cv2.inRange(png, (0, 0, 128), (0, 0, 128))
        mapped = cv2.warpAffine(mask, H[:2], (518, 518), flags=cv2.INTER_NEAREST)
        boxes[0, t] = tight(mapped > 0)
        view = cv2.warpAffine(bgr, H[:2], (518, 518), flags=cv2.INTER_AREA)
        if not cv2.imwrite(str(tmp / f"{t}.jpg"), view, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError("Could not save aligned RGB")
    if np.any(np.abs(np.diff(times) - 1e9 / 15) > 10000):
        raise ValueError("Unexpected HOI4D presentation timestamps")

    def load(t):
        with Image.open(tmp / f"{t}.jpg") as image:
            return np.array(image.convert("RGB"))

    writer.sequence(
        writer.args.recording or source.name,
        load,
        boxes,
        H @ K,
        times,
        corners,
        cameras,
        np.isfinite(boxes).all(-1),
        object_uids=[uid],
        masks=lambda _: valid,
    )
