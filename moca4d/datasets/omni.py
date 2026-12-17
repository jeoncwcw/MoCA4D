"""Convert selected Omni3D annotations with native or SAM 2.1 tight boxes."""

import json
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

from ..preparation import media_clip
from ..star import SIGNS
from .prompts import predictor, projection, segment


def convert(writer, source):
    args = writer.args
    data = json.loads(source.read_text(encoding="utf8"))
    allowed = set(json.loads(args.ids.read_text())) if args.ids else None
    images = data["images"]
    by_id = defaultdict(list)
    for ann in data["annotations"]:
        if (allowed is not None and ann["id"] not in allowed) or ann.get("ignore", False):
            continue
        if not ann.get("omni3d_eligible", True):
            continue
        if ann.get("behind_camera", False) or not ann.get("valid3D", True):
            continue
        by_id[ann["image_id"]].append(ann)
    sam = predictor(args.sam_weights, "l", args.device) if args.sam_weights else None
    base = args.image_root.resolve()
    selected = images[args.start :][: args.limit or None]
    missing = 0
    invalid_axes = 0
    for im in selected:
        objects = by_id.get(im["id"], [])
        if not objects:
            continue
        w, h = int(im["width"]), int(im["height"])
        K = np.array(im["K"], float)
        path = (base / im["file_path"]).resolve()
        if not path.is_relative_to(base):
            raise ValueError("Expected image file paths under --image-root")
        with Image.open(path) as img:
            if img.size != (w, h):
                raise ValueError(f"Image size mismatch for image {im['id']}")
            rgb = np.array(img.convert("RGB"))
        keep, boxes, rough, need_sam = [], [], [], []
        for ann in objects:
            xyz = np.asarray(ann["bbox3D_cam"], float)
            if (
                xyz.shape != (8, 3)
                or not np.isfinite(xyz).all()
                or xyz[:, 2].min() <= 0
                or min(ann["dimensions"]) <= 0
            ):
                continue
            if args.split == "train" and np.linalg.det(np.asarray(ann["R_cam"], float)) <= 0:
                invalid_axes += 1
                continue
            b = np.asarray(ann.get("bbox2D_tight", []), dtype=float)
            if (
                b.shape != (4,)
                or not np.isfinite(b).all()
                or (b[2:] <= b[:2]).any()
                or (b[2:] <= 0).any()
                or (b[:2] >= [w, h]).any()
            ):
                if sam is None:
                    missing += 1
                    continue
                need_sam.append(len(boxes))
                rough.append(projection(xyz, K, w, h))
                b = np.full(4, np.nan)
            boxes.append(b)
            keep.append(ann)
        if not keep:
            continue
        boxes = np.array(boxes)
        if need_sam:
            boxes[need_sam] = segment(sam, rgb, rough)
        valid = np.flatnonzero((boxes[:, 2:] > boxes[:, :2]).all(-1))
        if not len(valid):
            continue
        keep = [keep[i] for i in valid]
        ids = [int(a["id"]) for a in keep]
        dims = np.array([a["dimensions"] for a in keep], float)[:, None]
        center = np.array([a["center_cam"] for a in keep], float)[:, None]
        # Retain the annotated vertices for IoU and confidence targets. The
        # observation coder projects the original R_cam to SO(3) before encoding.
        rotation = np.array([a["R_cam"] for a in keep], float)[:, None]
        if args.split != "train":
            # A reflected local axis describes the same set of eight vertices.
            # Preserve all Objectron test instances, including left-handed ones.
            reflected = np.linalg.det(rotation[:, 0]) < 0
            rotation[reflected, 0, :, 2] *= -1
        raw = np.array([a["bbox3D_cam"] for a in keep], float)[:, None]
        target = dict(
            gt_center=center,
            gt_dims=dims,
            gt_rotation=rotation,
            gt_corners=raw,
            omni_affine=np.array(True),
        )
        for i, ann in enumerate(keep):
            xyz = SIGNS * dims[i, 0, ::-1] / 2
            expected = xyz @ rotation[i, 0].T + center[i, 0]
            if cdist(expected, raw[i, 0]).min(axis=1).max() > 1e-4 + 2e-5 * dims[i, 0].max():
                raise ValueError(
                    f"Check dimension and rotation convention in annotation {ann['id']}"
                )
        spec = dict(
            canvas="omni3d", boxes=boxes[valid, None], timestamp_ns=[0], object_id=ids, K=K
        )
        dest = writer.path()
        media_clip([rgb], spec, dest, targets=target)
        writer.add(dest, f"{source.stem}-{im['id']}", ids, 1)
    if invalid_axes:
        print(
            f"Excluded {invalid_axes} training annotations with nonpositive axis determinant."
        )
    if missing:
        print(
            f"Skipped {missing} annotations without tight boxes. Supply --sam-weights to fill them."
        )
