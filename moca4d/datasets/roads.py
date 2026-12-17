"""Virtual KITTI 2 and AV2 Sensor. The latter needs aligned pseudo boxes or SAM 2.1."""

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from ..data import read_arrays
from .geometry import annotations, interpolate_poses, invert, pose_wxyz
from .prompts import predictor, projection, segment

ALLOW = {
    "REGULAR_VEHICLE",
    "TRUCK",
    "BOX_TRUCK",
    "BUS",
    "SCHOOL_BUS",
    "TRUCK_CAB",
    "VEHICULAR_TRAILER",
    "BOLLARD",
    "CONSTRUCTION_CONE",
    "CONSTRUCTION_BARREL",
    "STOP_SIGN",
    "SIGN",
    "MESSAGE_BOARD_TRAILER",
    "MOBILE_PEDESTRIAN_CROSSING_SIGN",
}


def letterbox(w, h):
    s = 518 / max(w, h)
    rw, rh = round(w * s), round(h * s)
    sx, sy = rw / w, rh / h
    px, py = (518 - rw) // 2, (518 - rh) // 2
    H = np.array([[sx, 0, px + (sx - 1) / 2], [0, sy, py + (sy - 1) / 2], [0, 0, 1.0]])
    valid = cv2.warpAffine(
        np.ones((h, w), np.uint8), H[:2], (518, 518), flags=cv2.INTER_NEAREST
    ).astype(bool)
    return H, valid


SIZE = 518
GRID = 37


def sample(flow, valid):
    xy = (np.arange(GRID, dtype=np.float64) + 0.5) * SIZE / GRID - 0.5
    y, x = np.meshgrid(xy, xy, indexing="ij")
    x = x.ravel()
    y = y.ravel()
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    dx = x - x0
    dy = y - y0
    out = np.zeros((GRID * GRID, 2), np.float64)
    keep = np.ones(GRID * GRID, bool)
    for ox, oy, w in [
        (0, 0, (1 - dx) * (1 - dy)),
        (1, 0, dx * (1 - dy)),
        (0, 1, (1 - dx) * dy),
        (1, 1, dx * dy),
    ]:
        out += flow[y0 + oy, x0 + ox] * w[:, None]
        keep &= valid[y0 + oy, x0 + ox]
    # Same mask index as model's edge-coordinate cell center.
    keep &= valid[np.floor(y + 0.5).astype(int), np.floor(x + 0.5).astype(int)]
    keep &= np.isfinite(out).all(-1)
    out[~keep] = 0
    return (out / SIZE).astype(np.float32), keep


def read_rgb(path):
    frame = cv2.imread(str(path))
    if frame is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def rectified(path, H):
    image = cv2.warpAffine(read_rgb(path), H[:2], (518, 518), flags=cv2.INTER_AREA)
    ok, data = cv2.imencode(
        ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95]
    )
    if not ok:
        raise OSError("Could not encode RGB")
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def vkit_flow(path, H, mask, shape):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16 or raw.shape != (*shape, 3):
        raise ValueError(f"Need a 16-bit, three-channel forward flow PNG at {path}")
    h, w = shape
    valid = raw[..., 0] > 0
    flow = (raw[:, :, 2:0:-1].astype(np.float32) * (2 / 65535) - 1) * np.array(
        [w - 1, h - 1], np.float32
    )
    flow[~valid] = 0
    flow = cv2.warpAffine(flow, H[:2], (518, 518), flags=cv2.INTER_LINEAR) * np.diag(H)[
        :2
    ].astype(np.float32)
    good = (
        cv2.warpAffine(valid.astype(np.float32), H[:2], (518, 518), flags=cv2.INTER_LINEAR)
        > 0.999
    )
    yy, xx = np.mgrid[:518, :518]
    end = flow + np.stack([xx, yy], -1)
    inside = (
        cv2.remap(
            mask.astype(np.uint8),
            end.astype(np.float32),
            None,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        > 0
    )
    return sample(flow, good & mask & inside)


def vkitti(writer, source):
    args = writer.args
    cam = args.camera

    def table(name):
        frame = pd.read_csv(source / f"{name}.txt", sep=r"\s+")
        return frame[frame.cameraID == cam].sort_values("frame")

    poses = table("pose")
    bounds2 = table("bbox")
    intr = table("intrinsic")
    ex = np.loadtxt(source / "extrinsic.txt", skiprows=1, ndmin=2)
    ex = ex[ex[:, 1] == cam]
    ex = ex[np.argsort(ex[:, 0])]
    t = len(ex)
    if (
        t < 2
        or not np.array_equal(ex[:, 0], np.arange(t))
        or not np.array_equal(intr.frame.values, np.arange(t))
    ):
        raise ValueError("Expected one extrinsic and intrinsic per frame from index 0")
    E = ex[:, 2:].reshape(-1, 4, 4)
    E[:, :3, :3] = Rotation.from_matrix(E[:, :3, :3]).as_matrix()
    camera = invert(E)

    def rgb(i):
        return source / "frames" / "rgb" / f"Camera_{cam}" / f"rgb_{i:05d}.jpg"

    h, w = read_rgb(rgb(0)).shape[:2]
    H, mask = letterbox(w, h)
    K = np.broadcast_to(np.eye(3), (t, 3, 3)).copy()
    for i, j in [(0, 0), (1, 1), (0, 2), (1, 2)]:
        K[:, i, j] = intr[f"K[{i},{j}]"].values
    ids = sorted(poses.trackID.unique())
    lookup = {oid: i for i, oid in enumerate(ids)}
    obj = np.full((len(ids), t, 4, 4), np.nan)
    bounds = np.empty((len(ids), 2, 3))
    boxes = np.full((len(ids), t, 4), np.nan)
    if (
        np.max(np.abs(poses[["rotation_world_space_x", "rotation_world_space_z"]].values))
        >= 1e-6
    ):
        raise ValueError("Expected zero world pitch and roll")
    basis = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])
    for uid, group in poses.groupby("trackID"):
        i = lookup[uid]
        f = group.frame.values.astype(int)
        dims = group[["length", "width", "height"]].values
        if np.max(np.abs(dims - dims[0])) > 1e-5:
            raise ValueError("Vehicle dimensions changed")
        bounds[i] = np.stack([-dims[0] / 2, dims[0] / 2])
        r = Rotation.from_euler("y", group.rotation_world_space_y.values[:, None]).as_matrix()
        bottom = group[["world_space_X", "world_space_Y", "world_space_Z"]].values
        center = bottom - r[:, :, 1] * dims[:, 2, None] / 2
        obj[i, f] = np.eye(4)
        obj[i, f, :3, :3] = r @ basis
        obj[i, f, :3, 3] = center
        expected = group[["camera_space_X", "camera_space_Y", "camera_space_Z"]].values
        check = np.einsum("nij,nj->ni", E[f, :3, :3], bottom) + E[f, :3, 3]
        if np.max(np.abs(check - expected)) > 0.003:
            raise ValueError("VKITTI2 camera and world positions disagree")
    for row in bounds2.itertuples():
        lo, hi = np.array([[row.left, row.top, 1], [row.right + 1, row.bottom + 1, 1]]) @ H.T
        b = np.r_[lo[:2], hi[:2]].clip(0, 518)
        if row.number_pixels > 0 and np.all(b[2:] - b[:2] >= 2):
            boxes[lookup[row.trackID], int(row.frame)] = b
    times = np.arange(t, dtype=np.int64) * 100_000_000
    pose_ok = np.isfinite(obj).all((-1, -2))
    ok = pose_ok & np.isfinite(boxes).all(-1)
    geom = annotations(camera, obj, bounds, pose_ok, ok, times)

    def flow(i, _):
        path = source / "frames" / "forwardFlow" / f"Camera_{cam}" / f"flow_{i:05d}.png"
        return vkit_flow(path, H, mask, (h, w))

    name = args.recording or f"{source.parent.name}-{source.name}-cam{cam}"
    writer.sequence(
        name,
        lambda i: rectified(rgb(i), H),
        boxes,
        H @ K,
        times,
        geom["corners"],
        camera,
        ok,
        object_ids=ids,
        flow=None if args.no_flow else flow,
        masks=lambda _: mask,
    )


def av2(writer, source):
    """Match LiDAR annotation timestamps to the front camera, then interpolate world poses."""
    import pyarrow.feather as feather

    args = writer.args
    sensor = "ring_front_center"

    def df(path):
        return feather.read_table(source / path).to_pandas()

    def poses(frame):
        return pose_wxyz(
            frame[["tx_m", "ty_m", "tz_m"]].values.astype(float),
            frame[["qw", "qx", "qy", "qz"]].values.astype(float),
        )

    raw = df("annotations.feather")
    raw = raw[raw.category.isin(ALLOW)]
    ego = (
        df("city_SE3_egovehicle.feather")
        .sort_values("timestamp_ns")
        .drop_duplicates("timestamp_ns")
    )
    et, ep = ego.timestamp_ns.values.astype(np.int64), poses(ego)
    cal = df("calibration/egovehicle_SE3_sensor.feather")
    ec = poses(cal[cal.sensor_name == sensor].iloc[0])
    intr = df("calibration/intrinsics.feather")
    intr = intr[intr.sensor_name == sensor].iloc[0]
    w, h = int(intr.width_px), int(intr.height_px)
    H, mask = letterbox(w, h)
    K = np.array([[intr.fx_px, 0, intr.cx_px], [0, intr.fy_px, intr.cy_px], [0, 0, 1.0]])
    images = sorted(
        (source / "sensors" / "cameras" / sensor).glob("*.jpg"), key=lambda p: int(p.stem)
    )
    if len(images) < 2:
        raise ValueError("Need AV2 ring_front_center frames")
    it = np.array([int(p.stem) for p in images], np.int64)
    at = np.sort(raw.timestamp_ns.unique())
    pos = np.searchsorted(it, at).clip(1, len(it) - 1)
    pos = np.where(abs(it[pos] - at) < abs(it[pos - 1] - at), pos, pos - 1)
    aligned = abs(it[pos] - at) <= 25_000_000
    pos, at = pos[aligned], at[aligned]
    if len(pos) < 2 or len(np.unique(pos)) != len(pos):
        raise ValueError("AV2 camera alignment failed")
    times = it[pos]
    ce, cv, _ = interpolate_poses(et, ep, times, max_gap_ns=100_000_000)
    if not cv.all():
        raise ValueError("Missing ego poses at camera timestamps")
    camera = ce @ ec
    t = len(times)
    ids = sorted(raw.track_uuid.unique())
    obj = np.full((len(ids), t, 4, 4), np.nan)
    bounds = np.empty((len(ids), 2, 3))
    pv = np.zeros((len(ids), t), bool)
    counts = np.zeros_like(pv, int)
    for oi, uid in enumerate(ids):
        group = raw[raw.track_uuid == uid].sort_values("timestamp_ns")
        gt = group.timestamp_ns.values.astype(np.int64)
        dims = group[["length_m", "width_m", "height_m"]].values
        if np.max(abs(dims - dims[0])) >= 1e-5:
            raise ValueError("Expected fixed AV2 dimensions")
        bounds[oi] = [-dims[0] / 2, dims[0] / 2]
        if len(gt) < 2:
            continue
        eg, valid, _ = interpolate_poses(et, ep, gt, max_gap_ns=100_000_000)
        if valid.sum() < 2:
            continue
        world = eg @ poses(group)
        obj[oi], pv[oi], _ = interpolate_poses(
            gt[valid], world[valid], times, max_gap_ns=150_000_000
        )
        lookup = dict(zip(gt, group.num_interior_pts))
        counts[oi] = [lookup.get(stamp, 0) for stamp in at]
    geom = annotations(camera, obj, bounds, pv, pv, times)
    corners = geom["corners"]
    prompts = np.full((len(ids), t, 4), np.nan)
    for i, f in zip(*np.where(pv & (counts > 0))):
        if corners[i, f, :, 2].min() <= 0.1:
            continue
        b = projection(corners[i, f], K, w, h)
        if (b[2:] - b[:2] >= 4).all():
            prompts[i, f] = b
    if args.prompts:
        file = read_arrays(args.prompts)
        if not np.array_equal(file["timestamp_ns"], times):
            raise ValueError("AV2 prompt timestamps must match the selected camera frames")
        names = file["track_uuid"].tolist()
        if (
            len(set(names)) != len(names)
            or file["boxes"].shape != (len(names), t, 4)
            or not set(names).issubset(ids)
        ):
            raise ValueError("AV2 prompts require distinct matched UUIDs and pixel xyxy boxes")
        boxes = np.full_like(prompts, np.nan)
        for j, key in enumerate(names):
            boxes[ids.index(key)] = file["boxes"][j]
    else:
        sam = predictor(args.sam_weights, "s", args.device)
        boxes = np.full_like(prompts, np.nan)
        for f, p in enumerate(pos):
            which = np.flatnonzero(np.isfinite(prompts[:, f]).all(-1))
            if len(which):
                rgb = read_rgb(images[p])
                if rgb.shape[:2] != (h, w):
                    raise ValueError("Image size differs from AV2 calibration")
                boxes[which, f] = segment(sam, rgb, prompts[which, f], av2=True)
    boxes = (boxes * np.tile(np.diag(H)[:2], 2) + np.tile(H[:2, 2], 2)).clip(0, 518)
    ok = pv & np.isfinite(prompts).all(-1) & ((boxes[..., 2:] - boxes[..., :2]) >= 2).all(-1)
    writer.sequence(
        args.recording or source.name,
        lambda f: rectified(images[pos[f]], H),
        boxes,
        H @ K,
        times,
        corners,
        camera,
        ok,
        object_uids=ids,
        masks=lambda _: mask,
    )
