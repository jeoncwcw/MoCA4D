"""Read raw ADT VRS/CSV and HOT3D tar; all source files remain immutable."""

import csv
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain
from projectaria_tools.core.stream_id import StreamId

from .geometry import interpolate_poses, pose_wxyz


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def pose_dict(raw):
    return pose_wxyz(raw["translation_xyz"], raw["quaternion_wxyz"])


class ADTSource:
    dataset = "ADT"
    bbox_kind = "adt_native_2d_bbox"

    def __init__(self, folder, max_frames=0, max_pose_gap_ns=50_000_000, start_frame=0):
        self.folder = Path(folder)
        self.name = self.folder.name
        self.source_metadata = json.loads((self.folder / "metadata.json").read_text())
        if self.source_metadata.get("gt_time_domain") != "DEVICE_CAPTURE":
            raise ValueError("Unsupported ADT GT time domain; explicit mapping required")
        self.source_metadata["pose_interpolation_max_gap_ns"] = max_pose_gap_ns
        self.source_metadata["bbox_timestamp_tolerance_ns"] = 1_000_000
        instances = json.loads((self.folder / "instances.json").read_text())
        self.objects = [
            dict(value, uid=str(uid))
            for uid, value in instances.items()
            if value.get("instance_type") == "object" and value.get("rigidity") == "rigid"
        ]
        self.objects.sort(key=lambda x: int(x["uid"]))
        self.source_metadata["excluded_nonrigid_or_nonobject_ids"] = sorted(
            set(instances) - {x["uid"] for x in self.objects}
        )
        self.ids = [x["uid"] for x in self.objects]
        bounds = {}
        for row in csv_rows(self.folder / "3d_bounding_box.csv"):
            uid = row["object_uid"]
            value = np.array(
                [
                    [float(row[f"p_local_obj_{axis}min[m]"]) for axis in "xyz"],
                    [float(row[f"p_local_obj_{axis}max[m]"]) for axis in "xyz"],
                ]
            )
            if uid in bounds and not np.allclose(value, bounds[uid], rtol=0, atol=1e-7):
                if uid in self.ids:
                    raise ValueError(f"Rigid object {uid} has changing local bounds")
            bounds[uid] = value
        missing = set(self.ids) - set(bounds)
        if missing:
            raise ValueError(f"Missing local cuboids: {missing}")
        self.bounds = np.stack([bounds[uid] for uid in self.ids])
        self.provider = data_provider.create_vrs_data_provider(str(self.folder / "video.vrs"))
        if self.provider is None:
            raise ValueError("Cannot open ADT RGB VRS")
        self.stream = StreamId("214-1")
        self.calibration = self.provider.get_device_calibration().get_camera_calib("camera-rgb")
        all_times = np.asarray(
            self.provider.get_timestamps_ns(self.stream, TimeDomain.DEVICE_TIME), dtype=np.int64
        )
        end_frame = (
            min(start_frame + max_frames, len(all_times)) if max_frames else len(all_times)
        )
        self.indices = np.arange(start_frame, end_frame, dtype=np.int64)
        self.timestamps = all_times[self.indices]
        self.total_source_frames = len(all_times)
        self.source_metadata["selected_source_frame_start"] = start_frame
        rows = list(csv_rows(self.folder / "aria_trajectory.csv"))
        camera_times = np.array([int(x["tracking_timestamp_us"]) * 1000 for x in rows])
        device = pose_wxyz(
            [[float(x[f"t{a}_world_device"]) for a in "xyz"] for x in rows],
            [[float(x[f"q{a}_world_device"]) for a in "wxyz"] for x in rows],
        )
        device, camera_valid, self.camera_nearest_dt_ns = interpolate_poses(
            camera_times, device, self.timestamps, max_pose_gap_ns
        )
        self.camera_world = device @ self.calibration.get_transform_device_camera().to_matrix()
        grouped = defaultdict(list)
        wanted = set(self.ids)
        for row in csv_rows(self.folder / "scene_objects.csv"):
            if row["object_uid"] in wanted:
                grouped[row["object_uid"]].append(row)
        o, valid, deltas = [], [], []
        for uid in self.ids:
            rows = grouped[uid]
            if not rows:
                raise ValueError(f"Missing object poses: {uid}")
            times = [int(x["timestamp[ns]"]) for x in rows]
            poses = pose_wxyz(
                [[float(x[f"t_wo_{a}[m]"]) for a in "xyz"] for x in rows],
                [[float(x[f"q_wo_{a}"]) for a in "wxyz"] for x in rows],
            )
            pose, good, dt = interpolate_poses(times, poses, self.timestamps, max_pose_gap_ns)
            o.append(pose)
            valid.append(good & camera_valid)
            deltas.append(dt)
        self.object_world = np.stack(o)
        self.pose_valid = np.stack(valid)
        self.object_nearest_dt_ns = np.stack(deltas)
        n, t = len(self.ids), len(self.timestamps)
        self.native_boxes = np.full((n, t, 4), np.nan)
        self.visibility = np.full((n, t), np.nan)
        self.box_time_offset_ns = np.full(t, np.iinfo(np.int64).max, np.int64)
        boxes = defaultdict(dict)
        for row in csv_rows(self.folder / "2d_bounding_box.csv"):
            if row["stream_id"] == "214-1" and row["object_uid"] in wanted:
                time = int(row["timestamp[ns]"])
                uid = row["object_uid"]
                if uid in boxes[time]:
                    raise ValueError("Duplicate ADT RGB bbox at one timestamp")
                boxes[time][uid] = row
        times = np.array(sorted(boxes), np.int64)
        if not len(times):
            raise ValueError("No RGB 2D boxes")
        uid_index = {uid: j for j, uid in enumerate(self.ids)}
        for i, query in enumerate(self.timestamps):
            hi = int(np.searchsorted(times, query))
            candidates = [j for j in (hi - 1, hi) if 0 <= j < len(times)]
            j = min(candidates, key=lambda j: abs(int(times[j]) - int(query)))
            self.box_time_offset_ns[i] = int(times[j]) - int(query)
            if abs(self.box_time_offset_ns[i]) > 1_000_000:
                continue
            for uid, row in boxes[int(times[j])].items():
                j = uid_index[uid]
                self.native_boxes[j, i] = [
                    float(row[k])
                    for k in ("x_min[pixel]", "y_min[pixel]", "x_max[pixel]", "y_max[pixel]")
                ]
                self.visibility[j, i] = float(row["visibility_ratio[%]"])
        self.pose_reference_timestamps = self.timestamps.copy()

    def frame(self, index):
        image, record = self.provider.get_image_data_by_index(
            self.stream, int(self.indices[index])
        )
        if int(record.capture_timestamp_ns) != int(self.timestamps[index]):
            raise ValueError("VRS RGB capture timestamp differs from selected timeline")
        return np.asarray(image.to_numpy_array()), self.calibration

    def close(self):
        self.provider = None


class HOT3DSource:
    dataset = "HOT3D"
    bbox_kind = "hot3d_native_amodal_box"

    def __init__(self, path, models_info, max_frames=0, max_pose_gap_ns=None, start_frame=0):
        self.path = Path(path)
        self.name = self.path.stem
        self.tar = tarfile.open(self.path, "r")
        models = json.loads(Path(models_info).read_text())
        frame_keys = sorted(
            x.name.removesuffix(".info.json")
            for x in self.tar.getmembers()
            if x.name.endswith(".info.json")
        )
        self.total_source_frames = len(frame_keys)
        self.keys = (
            frame_keys[start_frame : start_frame + max_frames]
            if max_frames
            else frame_keys[start_frame:]
        )
        self.indices = np.array([int(x) for x in self.keys], np.int64)
        self.cameras, infos, frame_objects = [], [], []
        objects = {}
        for key in self.keys:
            info = self.json(key + ".info.json")
            if info["device"] != "Aria":
                raise ValueError("Expected HOT3D Aria RGB")
            infos.append(info)
            self.cameras.append(self.json(key + ".cameras.json")["214-1"])
            slim = {}
            for instances in self.json(key + ".objects.json").values():
                for raw in instances:
                    uid = str(raw["object_uid"])
                    if uid in slim:
                        raise ValueError("Duplicate object uid within HOT3D frame")
                    slim[uid] = {k: v for k, v in raw.items() if not k.startswith("masks_")}
                    bop_id = str(raw["object_bop_id"])
                    objects[uid] = {
                        "uid": uid,
                        "instance_name": raw["object_name"],
                        "object_bop_id": bop_id,
                        "instance_type": "object",
                        "rigidity": "rigid",
                        "model_info": models[bop_id],
                    }
            frame_objects.append(slim)
        self.source_metadata = {
            k: infos[0][k] for k in ("device", "participant_id", "sequence_id")
        }
        self.source_metadata["rgb_reference_timestamp_tolerance_ns"] = 1_000_000
        self.ids = sorted(objects, key=int)
        self.objects = [objects[uid] for uid in self.ids]
        bounds = []
        for obj in self.objects:
            m = obj["model_info"]
            lo = np.array([m[f"min_{a}"] for a in "xyz"])
            size = np.array([m[f"size_{a}"] for a in "xyz"])
            bounds.append(np.stack((lo, lo + size)))
        self.bounds = np.stack(bounds)
        self.timestamps = np.array([x["image_timestamps_ns"]["214-1"] for x in infos], np.int64)
        self.pose_reference_timestamps = np.array(
            [x["ref_timestamp_ns"] for x in infos], np.int64
        )
        self.camera_world = np.stack(
            [pose_dict(x["T_world_from_camera"]) for x in self.cameras]
        )
        n, t = len(self.ids), len(self.keys)
        self.object_world = np.full((n, t, 4, 4), np.nan)
        self.pose_valid = np.zeros((n, t), bool)
        self.native_boxes = np.full((n, t, 4), np.nan)
        self.visibility = np.full((n, t), np.nan)
        self.box_time_offset_ns = self.pose_reference_timestamps - self.timestamps
        self.camera_nearest_dt_ns = np.zeros(t, np.int64)
        self.object_nearest_dt_ns = np.broadcast_to(
            np.abs(self.box_time_offset_ns), (n, t)
        ).copy()
        for j, uid in enumerate(self.ids):
            for i, mapping in enumerate(frame_objects):
                if uid not in mapping:
                    continue
                raw = mapping[uid]
                self.object_world[j, i] = pose_dict(raw["T_world_from_object"])
                self.pose_valid[j, i] = abs(self.box_time_offset_ns[i]) <= 1_000_000
                box = raw.get("boxes_amodal", {}).get("214-1")
                if box is not None:
                    self.native_boxes[j, i] = box
                self.visibility[j, i] = raw.get(
                    "visibilities_predicted", raw.get("visibilities_modeled", {})
                ).get("214-1", np.nan)

    def json(self, filename):
        return json.load(self.tar.extractfile(filename))

    def frame(self, index):
        with Image.open(self.tar.extractfile(self.keys[index] + ".image_214-1.jpg")) as image:
            return np.asarray(image.convert("RGB")), self.cameras[index]

    def close(self):
        self.tar.close()
