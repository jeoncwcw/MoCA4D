"""Rectify HOT3D Aria and ADT recordings while transforming camera poses consistently."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ..prepare import rotation_reliable
from .geometry import annotations
from .rectification import Rectifier, RectifierCache
from .sources import ADTSource, HOT3DSource


def convert(writer, source):
    args = writer.args
    if args.dataset == "adt":
        reader = ADTSource(source, args.limit, start_frame=args.start)
    else:
        if not args.models_info:
            raise ValueError("HOT3D conversion requires --models-info")
        reader = HOT3DSource(source, args.models_info, args.limit, start_frame=args.start)
        reader.bounds *= args.model_scale
    with closing(reader), TemporaryDirectory(dir=writer.root) as tmp:
        extract(writer, reader, Path(tmp))


def extract(writer, reader, tmp):
    n, t = len(reader.ids), len(reader.timestamps)
    if n < 1 or t < 2:
        raise ValueError("Select at least two frames and one rigid object")
    ok = np.zeros((n, t), bool)
    boxes = np.full((n, t, 4), np.nan)
    k = np.zeros((t, 3, 3))
    poses = reader.camera_world.copy()
    cache = RectifierCache(518, writer.args.focal_scale, upright=True)
    rectifiers = []
    for i in range(t):
        rgb, calibration = reader.frame(i)
        if reader.dataset == "HOT3D":
            rectifier = cache.hot3d(calibration)
        else:
            rectifier = (
                rectifiers[0]
                if rectifiers
                else Rectifier(calibration, 518, writer.args.focal_scale, upright=True)
            )
        rectifiers.append(rectifier)
        k[i] = rectifier.K
        poses[i] = reader.camera_world[i] @ rectifier.T_source_from_target
        for j in range(n):
            boxes[j, i], valid = rectifier.box(reader.native_boxes[j, i])
            ok[j, i] = valid and reader.pose_valid[j, i] and reader.visibility[j, i] > 0
        Image.fromarray(rectifier.image(rgb)).save(tmp / f"{i}.jpg", quality=95, subsampling=0)
    geom = annotations(
        poses, reader.object_world, reader.bounds, reader.pose_valid, ok, reader.timestamps
    )
    pairs = geom["pair_valid"] & (np.diff(reader.indices) == 1)
    reliable = [rotation_reliable(obj) for obj in reader.objects]

    def load(i):
        with Image.open(tmp / f"{i}.jpg") as img:
            return np.array(img.convert("RGB"))

    group = reader.name
    if reader.dataset == "HOT3D":
        group = reader.source_metadata["sequence_id"]
    writer.sequence(
        writer.args.recording or group,
        load,
        boxes,
        k,
        reader.timestamps,
        geom["corners"],
        poses,
        ok,
        pairs=pairs,
        object_uids=reader.ids,
        reliable=np.array(reliable),
        masks=lambda i: rectifiers[i].valid_mask,
    )
