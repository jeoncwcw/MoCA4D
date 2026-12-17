"""Single-scene MOVi-F tracks, without TensorFlow or protobuf dependencies.

GT uses OpenCV camera axes and source cuboid corner order (000..111).
No Observation targets or Omni3D corner-order conversion are implied.
"""

import hashlib
import io
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from ..artifacts import save_npz
from ..preparation import media_clip
from .geometry import invert


def _crc_table():
    table = []
    for value in range(256):
        for _ in range(8):
            value = (value >> 1) ^ (0x82F63B78 if value & 1 else 0)
        table.append(value)
    return table


_CRC_TABLE = _crc_table()


def masked_crc32c(data):
    crc = 0xFFFFFFFF
    for byte in data:
        crc = _CRC_TABLE[(crc ^ byte) & 255] ^ (crc >> 8)
    crc ^= 0xFFFFFFFF
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _varint(data, offset):
    value = 0
    for shift in range(0, 70, 7):
        if offset >= len(data):
            raise ValueError("Truncated protobuf varint")
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
    raise ValueError("Invalid protobuf varint")


def _fields(data):
    offset = 0
    while offset < len(data):
        tag, offset = _varint(data, offset)
        field, wire = tag >> 3, tag & 7
        if field == 0:
            raise ValueError("Invalid protobuf field zero")
        if wire == 0:
            value, offset = _varint(data, offset)
        elif wire in (1, 2, 5):
            if wire == 2:
                size, offset = _varint(data, offset)
            else:
                size = 8 if wire == 1 else 4
            if offset + size > len(data):
                raise ValueError("Truncated protobuf field")
            value = data[offset : offset + size]
            offset += size
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
        yield field, wire, value


def _feature(data):
    result = []
    kinds = list(_fields(data))
    if len(kinds) != 1 or kinds[0][0] not in (1, 2, 3) or kinds[0][1] != 2:
        raise ValueError("Invalid TF Feature oneof")
    kind, _, values = kinds[0]
    for field, wire, value in _fields(values):
        if field != 1:
            raise ValueError("Invalid TF Feature list")
        if kind == 1 and wire == 2:
            result.append(bytes(value))
        elif kind == 2 and wire in (2, 5):
            result.extend(np.frombuffer(value, dtype="<f4").tolist())
        elif kind == 3 and wire in (0, 2):
            packed, offset = ([value], 0) if wire == 0 else ([], 0)
            if wire == 2:
                while offset < len(value):
                    number, offset = _varint(value, offset)
                    packed.append(number)
            result.extend(v - (1 << 64) if v >= (1 << 63) else v for v in packed)
        else:
            raise ValueError("Invalid TF Feature encoding")
    return result


def read_example(path, record_index=0, *, flow=True):
    """Read one uncompressed TFRecord; verify its length/data CRC32C.

    Dense flow and segmentation decoding can be skipped for evaluation.
    SHA256 identifies the selected record, not the entire multi-record shard.
    """
    if record_index < 0:
        raise ValueError("record_index must be nonnegative")
    path = Path(path)
    with path.open("rb") as stream:
        for index in range(record_index + 1):
            header = stream.read(12)
            if len(header) != 12:
                raise ValueError(f"Missing/truncated TFRecord {index} in {path}")
            length, crc = struct.unpack("<QI", header)
            if masked_crc32c(header[:8]) != crc:
                raise ValueError("TFRecord length CRC32C mismatch")
            if stream.tell() + length + 4 > path.stat().st_size:
                raise ValueError("Truncated TFRecord payload")
            if index != record_index:
                stream.seek(length + 4, 1)
                continue
            payload = stream.read(length)
            expected_crc = struct.unpack("<I", stream.read(4))[0]
    if masked_crc32c(payload) != expected_crc:
        raise ValueError("TFRecord data CRC32C mismatch")
    result = {}
    for field, wire, features in _fields(memoryview(payload)):
        if field != 1 or wire != 2:
            continue
        for _, _, entry in _fields(features):
            parts = {number: value for number, _, value in _fields(entry)}
            key = bytes(parts[1]).decode("utf-8")
            if (
                (flow and key in {"forward_flow", "backward_flow", "segmentations"})
                or key == "video"
                or key.startswith(("metadata/", "camera/", "instances/"))
            ):
                if key in result:
                    raise ValueError(f"Duplicate Example feature {key}")
                result[key] = _feature(parts[2])
    return result, hashlib.sha256(payload).hexdigest()


def quaternion_matrix(q):
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if q.shape[-1] != 4 or not np.isfinite(q).all() or (norm < 1e-10).any():
        raise ValueError("Expected finite, nonzero wxyz quaternions")
    w, x, y, z = np.moveaxis(q / norm, -1, 0)
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(q.shape[:-1] + (3, 3))


def scene_from_example(record, expected_video_name, expected_frames=24):
    def array(key, shape):
        value = np.asarray(record[key], dtype=np.float64).reshape(shape)
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {key}")
        return value

    name = record["metadata/video_name"][0].decode()
    n = int(record["metadata/num_instances"][0])
    t = int(record["metadata/num_frames"][0])
    h, w = (int(record[f"metadata/{key}"][0]) for key in ("height", "width"))
    if name != str(expected_video_name) or t != expected_frames or min(n, h, w) <= 0:
        raise ValueError(f"Unexpected scene {name}, frames={t}, instances={n}, size={(h, w)}")
    camera_R = quaternion_matrix(array("camera/quaternions", (t, 4)))
    camera_p = array("camera/positions", (t, 3))
    C = np.broadcast_to(np.eye(4), (t, 4, 4)).copy()
    C[:, :3, :3] = np.diag([1.0, -1.0, -1.0]) @ camera_R.transpose(0, 2, 1)
    C[:, :3, 3] = -np.einsum("tij,tj->ti", C[:, :3, :3], camera_p)
    object_world = np.broadcast_to(np.eye(4), (n, t, 4, 4)).copy()
    object_world[..., :3, :3] = quaternion_matrix(array("instances/quaternions", (n, t, 4)))
    object_world[..., :3, 3] = array("instances/positions", (n, t, 3))
    world = array("instances/bboxes_3d", (n, t, 8, 3))
    corners = np.einsum("tij,ntkj->ntki", C[:, :3, :3], world) + C[None, :, None, :3, 3]
    Q = C[None] @ object_world
    A = C[1:] @ invert(C[:-1])
    B = invert(A)[None] @ Q[:, 1:] @ invert(Q[:, :-1])
    transport = A[None] @ B
    transported = (
        corners[:, :-1] @ transport[..., :3, :3].swapaxes(-1, -2) + transport[..., None, :3, 3]
    )
    error = np.abs(transported - corners[:, 1:]).max()
    if error > 2e-4:
        raise ValueError(f"GT A/B corner transport failed: max error {error}")

    lengths = np.asarray(record["instances/bboxes/ragged_row_lengths_0"], dtype=np.int64)
    frame_lengths = np.asarray(
        record["instances/bbox_frames/ragged_row_lengths_0"], dtype=np.int64
    )
    flat_boxes = array("instances/bboxes/ragged_flat_values", (-1, 4))
    flat_frames = np.asarray(record["instances/bbox_frames/ragged_flat_values"], dtype=np.int64)
    if (
        lengths.shape != (n,)
        or not np.array_equal(lengths, frame_lengths)
        or (lengths < 0).any()
    ):
        raise ValueError("Invalid ragged bbox row lengths")
    if lengths.sum() != len(flat_boxes) or lengths.sum() != len(flat_frames):
        raise ValueError("Ragged bbox lengths do not match payload")
    boxes = np.zeros((n, t, 4), dtype=np.float32)
    valid = np.zeros((n, t), dtype=bool)
    offset = 0
    for obj, length in enumerate(lengths):
        frames = flat_frames[offset : offset + length]
        values = flat_boxes[offset : offset + length][:, [1, 0, 3, 2]]
        offset += length
        if len(np.unique(frames)) != length or ((frames < 0) | (frames >= t)).any():
            raise ValueError("Invalid/duplicate bbox frame indices")
        boxes[obj, frames] = values
        valid[obj, frames] = ((values >= 0) & (values <= 1)).all(-1) & (
            values[:, 2:] > values[:, :2]
        ).all(-1)
    valid &= array("instances/visibility", (n, t)) > 0
    focal = (
        float(record["camera/focal_length"][0]) / float(record["camera/sensor_width"][0]) * w
    )
    K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]])
    if len(record["video"]) != t:
        raise ValueError("RGB frame count mismatch")
    images = []
    for encoded in record["video"]:
        with Image.open(io.BytesIO(encoded)) as image:
            rgb = np.array(image.convert("RGB"))
        if rgb.shape != (h, w, 3):
            raise ValueError("RGB dimensions differ from metadata")
        images.append(rgb)
    return dict(
        name=name,
        images=images,
        boxes=boxes * [w, h, w, h],
        valid=valid,
        corners=corners,
        K=K,
        camera_world=invert(C),
        A=A,
        B=B,
    )


def bilinear(a, xy):
    """Sample pixel-index coordinates (x,y); callers separately reject OOB."""
    h, w = a.shape[:2]
    x, y = xy[:, 0].clip(0, w - 1), xy[:, 1].clip(0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    dx, dy = x - x0, y - y0
    shape = (-1,) + (1,) * (a.ndim - 2)
    dx, dy = dx.reshape(shape), dy.reshape(shape)
    return (
        a[y0, x0] * (1 - dx) * (1 - dy)
        + a[y0, x1] * dx * (1 - dy)
        + a[y1, x0] * (1 - dx) * dy
        + a[y1, x1] * dx * dy
    )


def centers(grid, size):
    yy, xx = np.mgrid[:grid, :grid]
    return (np.stack([xx, yy], -1).reshape(-1, 2) + 0.5) * size / grid - 0.5


def correspondences(flow_yx, backward_yx, seg0, seg1, grid=37, fb_threshold=1.0):
    """GT positions and conservative visible/interior mask, in source pixels."""
    h, w = seg0.shape
    if h != w:
        raise ValueError("MOVi-F flow expects square images")
    xy = centers(grid, w)
    displacement = bilinear(flow_yx, xy)[:, ::-1]
    target = xy + displacement
    valid = ((target >= 0) & (target <= w - 1)).all(-1)
    a = np.rint(xy).astype(int)
    b = np.rint(target.clip(0, w - 1)).astype(int)
    labels = seg0[a[:, 1], a[:, 0]].astype(np.int64)
    valid &= labels == seg1[b[:, 1], b[:, 0]]
    # Exclude mixed instance boundaries around both endpoints.
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            valid &= (
                seg0[(a[:, 1] + dy).clip(0, h - 1), (a[:, 0] + dx).clip(0, w - 1)] == labels
            )
            valid &= (
                seg1[(b[:, 1] + dy).clip(0, h - 1), (b[:, 0] + dx).clip(0, w - 1)] == labels
            )
    fb_error = np.linalg.norm(displacement + bilinear(backward_yx, target)[:, ::-1], axis=-1)
    valid &= fb_error <= fb_threshold
    return xy, target, labels, valid, fb_error


def flow_array(record, key, t, h, w):
    # TFDS default uint16 Tensor uses an int64 feature list, not encoded PNGs.
    a = np.asarray(record[key])
    if a.dtype.kind not in "iu" or a.size != t * h * w * 2:
        raise ValueError(
            f"Unsupported serialization for {key}; inspect shard schema before proceeding"
        )
    if a.min() < 0 or a.max() > 65535:
        raise ValueError("Invalid encoded flow")
    lo, hi = record["metadata/" + key + "_range"]
    return (a.reshape(t, h, w, 2).astype(np.float32) / 65535) * (hi - lo) + lo


def flow_targets(record, t, h, w):
    forward = flow_array(record, "forward_flow", t, h, w)
    backward = flow_array(record, "backward_flow", t, h, w)
    labels = np.stack(
        [np.asarray(Image.open(io.BytesIO(v))).squeeze() for v in record["segmentations"]]
    )
    if labels.shape != (t, h, w):
        raise ValueError("Expected an instance segmentation per frame")

    def sample(i, H):
        xy, end, _, mask, _ = correspondences(
            forward[i], -backward[i + 1], labels[i], labels[i + 1]
        )
        return (end - xy) / w, mask

    return sample


def count_records(source):
    size = source.stat().st_size
    with source.open("rb") as f:
        index = 0
        while f.tell() < size:
            header = f.read(12)
            if len(header) != 12:
                raise ValueError("Truncated TFRecord header")
            length, verify = struct.unpack("<QI", header)
            if masked_crc32c(header[:8]) != verify or f.tell() + length + 4 > size:
                raise ValueError("Invalid uncompressed TFRecord shard")
            f.seek(length + 4, 1)
            index += 1
    return index


def motion_scene(writer, scene, times, flow):
    """One 24-frame example per scene, with explicit visibility and shared flow."""
    visible = scene["valid"]
    pairs = visible[:, :-1] & visible[:, 1:]
    ids = np.flatnonzero(pairs.any(1))
    if not len(ids):
        raise ValueError(f"No visible pairs in {scene['name']}")
    boxes = scene["boxes"][ids].copy()
    boxes[~visible[ids]] = 0
    spec = dict(
        canvas="movi-f",
        boxes=boxes,
        object_id=ids,
        timestamp_ns=times,
        K=scene["K"],
        pair_valid=pairs[ids],
    )
    targets = dict(corners=scene["corners"][ids], A=scene["A"], B=scene["B"][ids])

    def extra(dst, H):
        if flow is not None:
            values, flags = zip(*(flow(i, H) for i in range(len(times) - 1)), strict=True)
            save_npz(
                dst / "flow.npz",
                flow=np.asarray(values, np.float32),
                valid=np.asarray(flags, bool),
            )

    path = writer.path()
    media_clip(scene["images"], spec, path, targets=targets, extra=extra)
    writer.add(path, scene["name"], ids, len(times))


def convert(writer, source):
    args = writer.args
    count = count_records(source)
    stop = min(count, args.start + args.limit) if args.limit else count
    for i in range(args.start, stop):
        record, _ = read_example(source, i, flow=not args.no_flow)
        name = record["metadata/video_name"][0].decode()
        scene = scene_from_example(record, name)
        t = len(scene["images"])
        h, w = scene["images"][0].shape[:2]
        fps = float(record.get("metadata/frame_rate", [args.fps])[0])
        times = np.rint(np.arange(t) * 1e9 / fps).astype(np.int64)
        sample = None if args.no_flow else flow_targets(record, t, h, w)
        if args.motion_scenes:
            if t >= args.minimum_frames:
                motion_scene(writer, scene, times, sample)
            continue
        writer.sequence(
            name,
            scene["images"].__getitem__,
            scene["boxes"],
            scene["K"],
            times,
            scene["corners"],
            scene["camera_world"],
            scene["valid"],
            flow=sample,
        )
