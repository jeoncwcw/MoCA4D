"""Read one contiguous clip with a fixed set of visible, prompted objects."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image


def read_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


class Clip:
    def __init__(self, root):
        self.root = Path(root)
        self.inputs = read_arrays(self.root / "inputs.npz")
        x = self.inputs
        for key in ("frame", "timestamp_ns", "object_id"):
            if (
                x[key].ndim != 1
                or x[key].dtype.kind not in "iu"
                or (x[key].dtype.kind == "u" and np.any(x[key] > np.iinfo(np.int64).max))
            ):
                raise ValueError(f"{key} must be a vector of integers")
            x[key] = x[key].astype(np.int64)
        self.frames = x["frame"]
        self.ids = x["object_id"]
        t, n = len(self.frames), len(self.ids)
        if (
            t < 1
            or n < 1
            or len(np.unique(self.ids)) != n
            or self.frames[0] < 0
            or np.any(np.diff(self.frames) != 1)
            or x["timestamp_ns"].shape != (t,)
            or np.any(np.diff(x["timestamp_ns"]) <= 0)
        ):
            raise ValueError(
                "Expected an ordered clip with distinct track IDs and consecutive frames"
            )
        if (
            x["K"].shape != (t, 3, 3)
            or not np.isfinite(x["K"]).all()
            or np.any(np.abs(np.linalg.det(x["K"])) < 1e-10)
            or (x["K"][:, [0, 1], [0, 1]] <= 0).any()
            or not np.allclose(x["K"][:, 2], [0, 0, 1])
        ):
            raise ValueError("Expected one invertible intrinsic matrix per frame")
        b = x["boxes"]
        allow_outside = (
            t == 1
            and "omni_prompt" in x
            and x["omni_prompt"].shape == ()
            and x["omni_prompt"].dtype == bool
            and x["omni_prompt"].item()
        )
        active = np.ones((n, t), bool)
        if "pair_valid" in x:
            valid = x["pair_valid"]
            if valid.shape != (n, t - 1) or valid.dtype != bool or not valid.any(1).all():
                raise ValueError("Expected [N,T-1] visibility with at least one pair per track")
            active[:] = False
            active[:, :-1] |= valid
            active[:, 1:] |= valid
        if (
            b.shape != (n, t, 4)
            or not np.isfinite(b).all()
            or (not allow_outside and (b.min() < 0 or b.max() > 1))
            or (allow_outside and ((b[..., 2:] <= 0).any() or (b[..., :2] >= 1).any()))
            or np.any(b[active, 2:] <= b[active, :2])
        ):
            raise ValueError("Expected normalized xyxy prompts for each track and frame")
        if x["valid_mask"].dtype != bool or x["valid_mask"].shape != (t, 518, 518):
            raise ValueError("Expected boolean image content masks [T,518,518]")

        if not x["valid_mask"][:, 7::14, 7::14].any(axis=(1, 2)).all():
            raise ValueError("Each frame needs at least one valid patch center")

    def path(self, frame):
        stem = self.root / "rgb" / f"{frame:03d}"
        png = stem.with_suffix(".png")
        return png if png.is_file() else stem.with_suffix(".jpg")

    def image(self, index):
        with Image.open(self.path(self.frames[index])) as image:
            if image.size != (518, 518):
                raise ValueError("RGB frames and intrinsics must share the 518-pixel canvas")
            return image.convert("RGB")

    def cache_key(self):
        digest = sha256((self.root / "inputs.npz").read_bytes())
        for frame in self.frames:
            digest.update(self.path(frame).read_bytes())
        return digest.hexdigest()

    def normalized_rgb(self, index, device):
        import torch

        rgb = (
            torch.from_numpy(np.array(self.image(index))).to(device).permute(2, 0, 1).float()
            / 255
        )
        return (
            (rgb - rgb.new_tensor([0.485, 0.456, 0.406])[:, None, None])
            / rgb.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        ).unsqueeze(0)

    def targets(self, branch="all"):
        y = read_arrays(self.root / "targets.npz")
        t, n = len(self.frames), len(self.ids)
        expected = {}
        if branch in ("observation", "all"):
            expected.update(
                gt_center=(n, t, 3),
                gt_dims=(n, t, 3),
                gt_rotation=(n, t, 3, 3),
                gt_corners=(n, t, 8, 3),
            )
        if branch in ("motion", "all"):
            expected.update(A=(t - 1, 4, 4), B=(n, t - 1, 4, 4), corners=(n, t, 8, 3))
        if not expected:
            raise ValueError("Unknown supervision type")
        for key, shape in expected.items():
            if key not in y or y[key].shape != shape or not np.isfinite(y[key]).all():
                raise ValueError(f"Expected finite {key} with shape {shape} in {self.root}")
        if "gt_dims" in expected:
            if (y["gt_dims"] <= 0).any() or (y["gt_center"][..., 2] <= 0).any():
                raise ValueError("Ground truth requires positive depth and dimensions")
            if "omni_affine" in y:
                if (
                    "A" in y
                    or t != 1
                    or y["omni_affine"].shape != ()
                    or y["omni_affine"].dtype != bool
                    or not y["omni_affine"].item()
                    or (np.linalg.det(y["gt_rotation"]) <= 0).any()
                ):
                    raise ValueError(
                        "Expected nonsingular right-handed single-frame Omni3D axes"
                    )
            else:
                validate_rotation(y["gt_rotation"])
        if "A" in expected:
            for name in ("A", "B"):
                validate_pose(y[name])
        if "object_uid" in y:
            uids = y["object_uid"]
            if (
                uids.shape != (n,)
                or uids.dtype.kind not in "iuU"
                or len(np.unique(uids)) != n
                or any(not str(x) for x in uids)
            ):
                raise ValueError("Expected N unique, nonempty object UIDs")
        if "camera_world" in y or "rotation_world" in y:
            if y.get("camera_world", np.empty(0)).shape != (t, 4, 4) or y.get(
                "rotation_world", np.empty(0)
            ).shape != (n, t, 3, 3):
                raise ValueError(
                    "Include both camera_world [T,4,4] and rotation_world [N,T,3,3]"
                )
            validate_pose(y["camera_world"])
            validate_rotation(y["rotation_world"])
        if "rotation_reliable" in y:
            flag = y["rotation_reliable"]
            if flag.dtype != bool or flag.shape not in ((n,), (n, t - 1)):
                raise ValueError("rotation_reliable must be boolean [N] or [N,T-1]")
        return y


def validate_rotation(r):
    if (
        not np.isfinite(r).all()
        or not np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=1e-4)
        or (np.linalg.det(r) <= 0).any()
    ):
        raise ValueError("Expected proper rotation matrices")


def validate_pose(x):
    if (
        x.shape[-2:] != (4, 4)
        or not np.isfinite(x).all()
        or not np.allclose(x[..., 3, :], [0, 0, 0, 1])
    ):
        raise ValueError("Expected homogeneous SE(3) matrices")
    validate_rotation(x[..., :3, :3])
