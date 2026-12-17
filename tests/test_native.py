"""Tiny synthetic source records exercise file formats without external datasets."""

import io
import json
import struct

import cv2
import numpy as np
import pytest
from PIL import Image

from moca4d.artifacts import read_manifest
from moca4d.data import Clip, read_arrays
from moca4d.datasets import main as convert
from moca4d.datasets.movi import masked_crc32c
from moca4d.star import SIGNS


def converted(tmp_path, name, source, *other):
    output = tmp_path / "converted"
    convert([name, str(source), "--split", "val", "--output", str(output), *map(str, other)])
    rows = read_manifest(output / "manifest.json")
    assert len(rows) == 1
    return Clip(rows[0]["clip"])


def test_omni3d(tmp_path):
    Image.new("RGB", (128, 72)).save(tmp_path / "frame.jpg")
    image = dict(
        id=8,
        file_path="frame.jpg",
        width=128,
        height=72,
        K=[[90, 0, 64], [0, 90, 36], [0, 0, 1]],
    )
    xyz = (SIGNS * [2, 1, 0.5] / 2 + [0, 0, 5]).tolist()
    ann = dict(
        image_id=8,
        id=3,
        dimensions=[0.5, 1, 2],
        center_cam=[0, 0, 5],
        R_cam=np.eye(3).tolist(),
        bbox3D_cam=xyz,
        bbox2D_tight=[44, 26, 84, 46],
    )
    source = tmp_path / "a.json"
    mirror = dict(
        ann, id=4, bbox2D_tight=[-2, 26, 84, 46], R_cam=np.diag([1.0, 1.0, -1.0]).tolist()
    )
    source.write_text(json.dumps(dict(images=[image], annotations=[ann, mirror])))
    clip = converted(tmp_path, "omni3d", source, "--image-root", tmp_path)
    target = clip.targets("observation")
    assert clip.inputs["boxes"][1, 0, 0] < 0
    for i in (0, 1):
        np.testing.assert_allclose(target["gt_corners"][i, 0], xyz)
        assert np.linalg.det(target["gt_rotation"][i, 0]) > 0
    assert clip.inputs["K"][0, 1, 1] == pytest.approx(90 * 518 / 128)
    assert clip.inputs["valid_mask"][0].sum() == 518 * round(72 * 518 / 128)
    train = tmp_path / "training"
    convert(
        [
            "omni3d",
            str(source),
            "--image-root",
            str(tmp_path),
            "--split",
            "train",
            "--output",
            str(train),
        ]
    )
    assert read_manifest(train / "manifest.json")[0]["objects"] == 1


def varint(v):
    out = bytearray()
    while v > 127:
        out.append(128 | (v & 127))
        v >>= 7
    out.append(v)
    return bytes(out)


def field(tag, payload):
    return varint(tag * 8 + 2) + varint(len(payload)) + payload


def example(items):
    fields = []
    for name, values in items.items():
        if isinstance(values[0], bytes):
            value = field(1, b"".join(field(1, b) for b in values))
        elif np.asarray(values).dtype.kind == "f":
            value = field(2, field(1, np.asarray(values, "<f4").tobytes()))
        else:
            value = field(3, field(1, b"".join(varint(v) for v in values)))
        fields.append(field(1, field(1, name.encode()) + field(2, value)))
    payload = field(1, b"".join(fields))
    header = struct.pack("<Q", len(payload))
    return (
        header
        + struct.pack("<I", masked_crc32c(header))
        + payload
        + struct.pack("<I", masked_crc32c(payload))
    )


def test_movi_f_with_flow_and_crc(tmp_path):
    n = 24
    rgb = io.BytesIO()
    Image.new("RGB", (40, 40)).save(rgb, format="PNG")
    seg = io.BytesIO()
    Image.new("L", (40, 40), 1).save(seg, format="PNG")
    entries = {
        "metadata/video_name": [b"example"],
        "metadata/num_instances": [1],
        "metadata/num_frames": [n],
        "metadata/height": [40],
        "metadata/width": [40],
        "camera/focal_length": [35.0],
        "camera/sensor_width": [32.0],
        "camera/positions": [0.0] * 3 * n,
        "camera/quaternions": [1.0, 0.0, 0.0, 0.0] * n,
        "instances/quaternions": [1.0, 0.0, 0.0, 0.0] * n,
        "instances/positions": [0.0, 0.0, -5.0] * n,
        "instances/bboxes_3d": (SIGNS * 0.5 + [0, 0, -5]).ravel().tolist() * n,
        "instances/bboxes/ragged_row_lengths_0": [n],
        "instances/bbox_frames/ragged_row_lengths_0": [n],
        "instances/bboxes/ragged_flat_values": [0.2, 0.3, 0.8, 0.7] * n,
        "instances/bbox_frames/ragged_flat_values": list(range(n)),
        "instances/visibility": [10] * n,
        "video": [rgb.getvalue()] * n,
        "segmentations": [seg.getvalue()] * n,
    }
    for key in ["forward_flow", "backward_flow"]:
        entries[key] = [0] * n * 40 * 40 * 2
        entries["metadata/" + key + "_range"] = [0.0, 1.0]
    record = tmp_path / "sample.tfrecord"
    payload = example(entries)
    record.write_bytes(payload)
    c = converted(tmp_path, "movi-f", record)
    y = c.targets()
    assert np.allclose(y["A"], np.eye(4)) and np.allclose(y["B"], np.eye(4))
    flow = read_arrays(c.root / "flow.npz")
    assert flow["valid"].shape == (23, 1369) and flow["valid"].any()
    np.testing.assert_array_equal(flow["flow"], 0)
    # The scene layout keeps both visible segments and excludes the missing frame.
    entries["instances/visibility"][11] = 0
    record.write_bytes(example(entries))
    scene_dir = tmp_path / "with_gap"
    convert(
        [
            "movi-f",
            str(record),
            "--split",
            "train",
            "--motion-scenes",
            "--output",
            str(scene_dir),
        ]
    )
    rows = read_manifest(scene_dir / "manifest.json")
    assert len(rows) == 1 and rows[0]["frames"] == 24 and "flow" in rows[0]
    scene = Clip(rows[0]["clip"])
    assert scene.targets("motion")["corners"].shape == (1, 24, 8, 3)
    assert np.flatnonzero(~scene.inputs["pair_valid"][0]).tolist() == [10, 11]
    assert read_arrays(rows[0]["flow"])["flow"].shape == (23, 1369, 2)
    record.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    with pytest.raises(ValueError, match="CRC"):
        convert(["movi-f", str(record), "--output", str(tmp_path / "bad"), "--split", "val"])
    assert not (tmp_path / "bad").exists()


def test_hoi4d(tmp_path):
    if not cv2.getBuildInformation().count("FFMPEG"):
        pytest.skip("OpenCV video support required")
    for name in ["objpose", "3Dseg", "2Dseg/mask", "align_rgb"]:
        (tmp_path / name).mkdir(parents=True)
    np.save(tmp_path / "intrin.npy", [[50, 0, 32], [0, 50, 24], [0, 0, 1.0]])
    video = cv2.VideoWriter(
        str(tmp_path / "align_rgb/image.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (64, 48)
    )
    assert video.isOpened()
    obj = dict(
        id=1,
        dimensions=dict(length=1, width=2, height=0.5),
        center=dict(x=0, y=0, z=4),
        rotation=dict(x=0, y=0, z=0),
    )
    with (tmp_path / "3Dseg/output.log").open("w") as stream:
        for i in range(3):
            print(i, i, i + 1, file=stream)
            np.savetxt(stream, np.eye(4))
            a = np.zeros((48, 64, 3), np.uint8)
            a[10:30, 10:40, 2] = 128
            cv2.imwrite(str(tmp_path / f"2Dseg/mask/{i:05d}.png"), a)
            video.write(a)
            (tmp_path / f"objpose/{i:05d}.json").write_text(json.dumps({"dataList": [obj]}))
    video.release()
    clip = converted(tmp_path, "hoi4d", tmp_path, "--intrinsics", tmp_path / "intrin.npy")
    assert np.allclose(clip.targets()["B"], np.eye(4))


def test_vkitti2(tmp_path):
    pd = pytest.importorskip("pandas")
    nums = [0, 1, 2]

    def table(name, values):
        pd.DataFrame(dict(frame=nums, cameraID=0, **values)).to_csv(
            tmp_path / f"{name}.txt", sep=" ", index=False
        )

    table("intrinsic", {"K[0,0]": 80, "K[1,1]": 80, "K[0,2]": 48, "K[1,2]": 24})
    table(
        "pose",
        dict(
            trackID=7,
            length=2.0,
            width=1.0,
            height=1.0,
            rotation_world_space_x=0.0,
            rotation_world_space_z=0.0,
            rotation_world_space_y=0.0,
            world_space_X=0.0,
            world_space_Y=0.5,
            world_space_Z=7.0,
            camera_space_X=0.0,
            camera_space_Y=0.5,
            camera_space_Z=7.0,
        ),
    )
    table("bbox", dict(trackID=7, left=20, top=15, right=75, bottom=30, number_pixels=20))
    table("extrinsic", {str(i): v for i, v in enumerate(np.eye(4).ravel())})
    for folder in ["rgb", "forwardFlow"]:
        (tmp_path / "frames" / folder / "Camera_0").mkdir(parents=True)
    for i in nums:
        Image.new("RGB", (96, 48)).save(tmp_path / f"frames/rgb/Camera_0/rgb_{i:05d}.jpg")
        if i < 2:
            bgr = np.full((48, 96, 3), 32768, np.uint16)
            assert cv2.imwrite(
                str(tmp_path / f"frames/forwardFlow/Camera_0/flow_{i:05d}.png"), bgr
            )
    c = converted(tmp_path, "vkitti2", tmp_path)
    np.testing.assert_allclose(c.targets()["gt_center"][0, 1], [0.0, 0.0, 7.0])
    assert c.ids.tolist() == [7]
    flow = read_arrays(c.root / "flow.npz")
    assert flow["valid"].shape == (2, 1369) and flow["valid"].any()


def test_av2_timestamped_boxes(tmp_path):
    pd = pytest.importorskip("pandas")
    feather = pytest.importorskip("pyarrow.feather")
    times = np.arange(4, dtype=np.int64) * 100_000_000
    camera = "ring_front_center"

    def table(path, **kw):
        p = tmp_path / (path + ".feather")
        p.parent.mkdir(exist_ok=True, parents=True)
        feather.write_feather(pd.DataFrame(kw), p)

    def pose(z=0):
        return dict(tx_m=0.0, ty_m=0.0, tz_m=z, qw=1.0, qx=0.0, qy=0.0, qz=0.0)

    table("city_SE3_egovehicle", timestamp_ns=times, **pose())
    table(
        "annotations",
        timestamp_ns=times,
        track_uuid="vehicle",
        category="REGULAR_VEHICLE",
        num_interior_pts=32,
        length_m=2,
        width_m=1,
        height_m=1,
        **pose(8),
    )
    table("calibration/egovehicle_SE3_sensor", sensor_name=[camera], **pose())
    table(
        "calibration/intrinsics",
        sensor_name=[camera],
        width_px=128,
        height_px=72,
        fx_px=120,
        fy_px=120,
        cx_px=64,
        cy_px=36,
    )
    images = tmp_path / "sensors" / "cameras" / camera
    images.mkdir(parents=True)
    for t in times:
        Image.new("RGB", (128, 72)).save(images / f"{int(t)}.jpg")
    np.savez(
        tmp_path / "prompts.npz",
        track_uuid=["vehicle"],
        timestamp_ns=times,
        boxes=np.array([[[50.0, 30.0, 80.0, 43.0]] * len(times)]),
    )
    c = converted(tmp_path, "av2", tmp_path, "--prompts", tmp_path / "prompts.npz")
    np.testing.assert_allclose(c.targets()["A"], np.stack([np.eye(4)] * 3))
    np.testing.assert_allclose(c.targets()["gt_center"][0, 0], [0, 0, 8])


def test_hot3d_aria(tmp_path):
    pytest.importorskip("projectaria_tools")
    import tarfile

    src = tmp_path / "clip-0.tar"
    pose = dict(translation_xyz=[0, 0, 0], quaternion_wxyz=[1, 0, 0, 0])
    cam = dict(
        T_world_from_camera=pose,
        calibration=dict(
            T_device_from_camera=pose,
            label="camera-rgb",
            projection_model_type="CameraModelType.FISHEYE624",
            projection_params=[60.0, 63.5, 63.5] + [0.0] * 12,
            image_width=128,
            image_height=128,
            max_solid_angle=1.4,
            serial_number="0",
        ),
    )
    rgb = io.BytesIO()
    Image.new("RGB", (128, 128)).save(rgb, format="JPEG")
    obj = dict(
        object_uid="45",
        object_name="cup",
        object_bop_id=1,
        T_world_from_object=dict(pose, translation_xyz=[0, 0, 2]),
        boxes_amodal={"214-1": [40, 40, 80, 80]},
        visibilities_predicted={"214-1": 0.8},
    )
    with tarfile.open(src, "w") as f:
        for i in range(3):
            info = dict(
                device="Aria",
                participant_id=0,
                sequence_id=1,
                image_timestamps_ns={"214-1": i * 33_333_333},
                ref_timestamp_ns=i * 33_333_333,
            )
            entries = {
                "info.json": info,
                "objects.json": {"1": [obj]},
                "cameras.json": {"214-1": cam},
                "image_214-1.jpg": rgb.getvalue(),
            }
            for name, data in entries.items():
                info = tarfile.TarInfo(f"{i:06d}.{name}")
                content = data if isinstance(data, bytes) else json.dumps(data).encode()
                info.size = len(content)
                f.addfile(info, io.BytesIO(content))
    models = tmp_path / "models_info.json"
    models.write_text(
        json.dumps(
            {"1": {f"{k}_{a}": v for a in "xyz" for k, v in [("min", -0.1), ("size", 0.2)]}}
        )
    )
    c = converted(tmp_path, "hot3d", src, "--models-info", models)
    np.testing.assert_allclose(c.targets()["gt_dims"][0, 0], [0.2, 0.2, 0.2])
    assert c.inputs["valid_mask"].any()


def test_adt_pose_and_static_records():
    from moca4d.datasets.geometry import interpolate_poses

    a, b = np.eye(4), np.eye(4)
    b[0, 3] = 2.0
    q = np.array([0, 25_000_000, 100_000_000])
    interpolated, ok, _ = interpolate_poses(np.array([0, 50_000_000]), np.stack([a, b]), q)
    assert ok.tolist() == [True, True, False]
    assert interpolated[1, 0, 3] == 1.0
    const, valid, _ = interpolate_poses([-1], np.asarray([b]), q)
    assert valid.all() and np.allclose(const, b)


def test_adt_csv_alignment_with_mock_vrs(tmp_path, monkeypatch):
    """Exercise all CSVs and real calibration while replacing the proprietary VRS recording."""
    import csv
    from types import SimpleNamespace

    pytest.importorskip("projectaria_tools")
    from projectaria_tools.core import calibration

    from moca4d.datasets.sources import data_provider

    times = [0, 33_333_000, 66_666_000]

    def save_csv(name, rows):
        with (tmp_path / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    (tmp_path / "metadata.json").write_text(json.dumps(dict(gt_time_domain="DEVICE_CAPTURE")))
    (tmp_path / "instances.json").write_text(
        json.dumps({"11": dict(instance_type="object", rigidity="rigid")})
    )
    save_csv(
        "3d_bounding_box.csv",
        [
            {
                "object_uid": 11,
                **{
                    f"p_local_obj_{a}{m}[m]": v
                    for a in "xyz"
                    for m, v in [("min", -0.2), ("max", 0.2)]
                },
            }
        ],
    )
    save_csv(
        "aria_trajectory.csv",
        [
            {
                "tracking_timestamp_us": t // 1000,
                **{f"t{a}_world_device": 0.0 for a in "xyz"},
                **{f"q{a}_world_device": int(a == "w") for a in "wxyz"},
            }
            for t in times
        ],
    )
    save_csv(
        "scene_objects.csv",
        [
            {
                "object_uid": 11,
                "timestamp[ns]": -1,
                **{f"t_wo_{a}[m]": 4.0 * (a == "z") for a in "xyz"},
                **{f"q_wo_{a}": int(a == "w") for a in "wxyz"},
            }
        ],
    )
    save_csv(
        "2d_bounding_box.csv",
        [
            {
                "stream_id": "214-1",
                "object_uid": 11,
                "timestamp[ns]": t,
                "x_min[pixel]": 35,
                "x_max[pixel]": 100,
                "y_min[pixel]": 35,
                "y_max[pixel]": 100,
                "visibility_ratio[%]": 100,
            }
            for t in times
        ],
    )
    calib = calibration.get_linear_camera_calibration(128, 128, 80.0)
    image = SimpleNamespace(to_numpy_array=lambda: np.zeros((128, 128, 3), np.uint8))
    reader = SimpleNamespace(
        get_device_calibration=lambda: SimpleNamespace(get_camera_calib=lambda label: calib),
        get_timestamps_ns=lambda stream, domain: times,
        get_image_data_by_index=lambda stream, index: (
            image,
            SimpleNamespace(capture_timestamp_ns=times[index]),
        ),
    )
    monkeypatch.setattr(data_provider, "create_vrs_data_provider", lambda _: reader)
    clip = converted(tmp_path, "adt", tmp_path)
    np.testing.assert_array_equal(clip.inputs["timestamp_ns"], times)
    assert np.allclose(clip.targets()["B"], np.eye(4))
