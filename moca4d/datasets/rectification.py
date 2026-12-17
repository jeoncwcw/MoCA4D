"""Official Aria FISHEYE624 -> linear camera, with an explicit valid mask."""

import hashlib
import json

import cv2
import numpy as np
from projectaria_tools.core import calibration
from projectaria_tools.core.sophus import SE3

from .geometry import pose_wxyz


def calibration_from_hot3d(camera):
    raw = camera["calibration"]
    transform = raw["T_device_from_camera"]
    matrix = pose_wxyz(transform["translation_xyz"], transform["quaternion_wxyz"])
    model = getattr(calibration.CameraModelType, raw["projection_model_type"].split(".")[-1])
    return calibration.CameraCalibration(
        raw["label"],
        model,
        np.asarray(raw["projection_params"], np.float64),
        SE3.from_matrix(matrix),
        int(raw["image_width"]),
        int(raw["image_height"]),
        None,
        float(raw["max_solid_angle"]),
        raw["serial_number"],
    )


class Rectifier:
    def __init__(self, source, size=518, focal_scale=1.0, upright=False):
        self.source = source
        self.width, self.height = map(int, source.get_image_size())
        self.size = int(size)
        focal = (
            float(np.asarray(source.get_focal_lengths()).mean())
            * size
            / max(self.width, self.height)
            * focal_scale
        )
        self.target = calibration.get_linear_camera_calibration(
            size, size, focal, "camera-rgb", source.get_transform_device_camera()
        )
        if upright:
            self.target = calibration.rotate_camera_calib_cw90deg(self.target)
        parameters = self.target.get_projection_params()
        self.K = np.array(
            [[parameters[0], 0, parameters[2]], [0, parameters[1], parameters[3]], [0, 0, 1]],
            np.float64,
        )
        yy, xx = np.mgrid[: self.height, : self.width].astype(np.float32)
        # Generate the native-axis map and rotate the map itself. The official
        # distortion helper swaps intrinsics; it is not an extrinsic pose warp.
        native_target = calibration.get_linear_camera_calibration(
            size, size, focal, "camera-rgb", source.get_transform_device_camera()
        )
        self.map_x = calibration.distort_by_calibration(xx, native_target, source).astype(
            np.float32
        )
        self.map_y = calibration.distort_by_calibration(yy, native_target, source).astype(
            np.float32
        )
        white = np.full((self.height, self.width), 255, np.uint8)
        valid = calibration.distort_by_calibration(white, native_target, source)
        if upright:
            self.map_x = np.rot90(self.map_x, k=3).copy()
            self.map_y = np.rot90(self.map_y, k=3).copy()
            valid = np.rot90(valid, k=3).copy()
        self.upright = upright
        self.T_source_from_target = (
            np.linalg.inv(source.get_transform_device_camera().to_matrix())
            @ self.target.get_transform_device_camera().to_matrix()
        )
        if np.linalg.norm(self.T_source_from_target[:3, 3]) > 1e-9:
            raise ValueError("Rectification must not move the camera centre")
        self.valid_mask = (
            (valid >= 254)
            & (self.map_x >= 0)
            & (self.map_y >= 0)
            & (self.map_x <= self.width - 1)
            & (self.map_y <= self.height - 1)
        )
        self.map_x[~self.valid_mask] = -1
        self.map_y[~self.valid_mask] = -1
        self._x = self.map_x[self.valid_mask]
        self._y = self.map_y[self.valid_mask]
        dest_y, dest_x = np.nonzero(self.valid_mask)
        self._dest_x, self._dest_y = dest_x, dest_y

    def image(self, rgb):
        if rgb.shape != (self.height, self.width, 3):
            raise ValueError(f"Calibration/image size mismatch: {rgb.shape}")
        output = cv2.remap(
            rgb, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        output[~self.valid_mask] = 0
        return output

    def box(self, native_xyxy):
        """Envelope of the rectified native rectangle; not a modal-mask box.

        Test every destination pixel against its exact source lookup. This
        captures curved edges and avoids treating a fisheye box as four points.
        The result uses half-open pixel edges [xmin,ymin,xmax,ymax].
        """
        x0, y0, x1, y1 = np.asarray(native_xyxy, np.float64)
        if not np.isfinite([x0, y0, x1, y1]).all() or x1 <= x0 or y1 <= y0:
            return np.full(4, np.nan), False
        selected = (self._x >= x0) & (self._x <= x1) & (self._y >= y0) & (self._y <= y1)
        if not selected.any():
            return np.full(4, np.nan), False
        x, y = self._dest_x[selected], self._dest_y[selected]
        return np.array([x.min(), y.min(), x.max() + 1, y.max() + 1], np.float64), True

    def description(self):
        parameters = np.asarray(self.source.get_projection_params()).tolist()
        return {
            "source_size": [self.width, self.height],
            "output_size": [self.size, self.size],
            "source_projection_params": parameters,
            "K": self.K.tolist(),
            "T_device_from_camera": self.source.get_transform_device_camera()
            .to_matrix()
            .tolist(),
            "camera_axis_policy": "upright_cw90_with_pose_basis_change"
            if self.upright
            else "preserve_native_rgb_axes_no_upright_rotation",
            "T_source_from_target": self.T_source_from_target.tolist(),
            "valid_fraction": float(self.valid_mask.mean()),
            "horizontal_pinhole_fov_deg": float(
                np.degrees(2 * np.arctan(self.size / (2 * self.K[0, 0])))
            ),
            "bbox_policy": "rectified_native_rectangle_envelope_not_modal_mask",
        }


class RectifierCache:
    def __init__(self, size, focal_scale, upright=False):
        self.size, self.focal_scale, self.upright = size, focal_scale, upright
        self.items = {}

    def hot3d(self, camera):
        key = hashlib.sha256(
            json.dumps(camera["calibration"], sort_keys=True).encode()
        ).hexdigest()
        if key not in self.items:
            self.items[key] = Rectifier(
                calibration_from_hot3d(camera), self.size, self.focal_scale, self.upright
            )
        return self.items[key]
