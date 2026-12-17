"""Extract a jointly visible interval from a MoCA4D prepared recording."""

import argparse
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np

from .data import read_arrays
from .preparation import media_clip, new_clip


def rotation_reliable(obj):
    """Rotation alone cannot qualify objects with annotated rotational symmetry."""
    model = obj.get("model_info") or {}
    symmetry = obj.get("rotational_symmetry") or {}
    return not (
        symmetry.get("axes")
        or model.get("symmetries_continuous")
        or model.get("symmetries_discrete")
        or obj.get("symmetry")
    )


def prepare(recording, output, objects, start, length):
    if start < 0 or length < 1 or not objects or len(set(objects)) != len(objects):
        raise ValueError(
            "Choose a nonnegative start, at least one frame and distinct object IDs"
        )
    t = np.arange(start, start + length)
    with new_clip(output) as dst:
        with np.load(recording / "annotations.npz", allow_pickle=False) as a:
            if min(objects) < 0 or max(objects) >= len(a["boxes"]) or t[-1] >= len(a["K"]):
                raise IndexError("Object or frame outside recording")
            if "clip_ids" in a and len(np.unique(a["clip_ids"][t])) != 1:
                raise ValueError("Split this interval at the clip boundary")
            if "temporal_adjacent" in a and not a["temporal_adjacent"][t[:-1]].all():
                raise ValueError("Split this interval at the time gap")
            if not (
                a["observation_valid"][objects][:, t].all()
                and a["dynamic_pair_valid"][objects][:, t[:-1]].all()
            ):
                raise ValueError("Split this interval at the visibility or pose gap")
            np.savez_compressed(
                dst / "inputs.npz",
                frame=t,
                object_id=objects,
                timestamp_ns=a["timestamps_ns"][t],
                boxes=a["boxes"][objects][:, t],
                K=a["K"][t],
                valid_mask=a["valid_masks"][a["calibration_indices"][t]].astype(bool),
            )
            extra = {}
            meta = recording / "metadata.json"
            if meta.is_file():
                records = json.loads(meta.read_text()).get("objects")
                if records is not None:
                    extra["object_uid"] = np.array(
                        [str(records[i].get("uid", i)) for i in objects]
                    )
                    extra["rotation_reliable"] = np.array(
                        [rotation_reliable(records[i]) for i in objects]
                    )
            if "camera_world" in a and "box_pose_world" in a:
                extra["camera_world"] = a["camera_world"][t]
                extra["rotation_world"] = a["box_pose_world"][objects][:, t, :3, :3]
            np.savez_compressed(
                dst / "targets.npz",
                **extra,
                A=a["A"][t[:-1]],
                B=a["B"][objects][:, t[:-1]],
                corners=a["corners"][objects][:, t],
                gt_center=a["box_center_camera"][objects][:, t],
                gt_dims=a["observation_dims_wlh"][objects][:, t][:, :, [0, 2, 1]],
                gt_rotation=a["observation_rotation_camera"][objects][:, t],
                gt_corners=a["observation_corners_camera"][objects][:, t],
            )
        with tarfile.open(recording / "rgb.tar") as tar:
            for frame in t:
                member = tar.getmember(f"{frame:06d}.jpg")
                if not member.isfile():
                    raise ValueError("Expected regular RGB entries")

                with (
                    tar.extractfile(f"{frame:06d}.jpg") as image,
                    (dst / "rgb" / f"{frame:03d}.jpg").open("wb") as out,
                ):
                    shutil.copyfileobj(image, out)


def source_images(path):
    import cv2

    if path.is_dir():
        files = sorted(
            p for p in path.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        for filename in files:
            rgb = cv2.imread(str(filename), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if rgb is None:
                raise ValueError(f"Cannot decode {filename}")
            yield cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    else:
        if not path.is_file():
            raise FileNotFoundError(path)
        video = cv2.VideoCapture(str(path))
        if not video.isOpened():
            raise ValueError(f"Cannot open video {path}")
        try:
            while True:
                ok, bgr = video.read()
                if not ok:
                    break
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            video.release()


def main(argv=None):
    p = argparse.ArgumentParser(prog="moca4d prepare", description="Prepare a prompted clip.")
    sub = p.add_subparsers(dest="kind", required=True)
    rec = sub.add_parser(
        "recording", help="Extract a jointly visible interval from a common recording"
    )
    rec.add_argument("recording", type=Path)
    rec.add_argument("output", type=Path)
    rec.add_argument("--objects", type=int, nargs="+", required=True)
    rec.add_argument("--start", type=int, required=True)
    rec.add_argument("--length", type=int, default=24)
    media = sub.add_parser("media", help="Letterbox a video or a sorted image directory")
    media.add_argument("source", type=Path)
    media.add_argument(
        "--prompts", type=Path, required=True, help="JSON or NPZ with K, boxes and times"
    )
    media.add_argument("--output", type=Path, required=True)
    media.add_argument(
        "--keep-source", action="store_true", help="Retain the unpadded frames for rendering"
    )
    args = p.parse_args(argv)
    if args.kind == "recording":
        prepare(args.recording, args.output, args.objects, args.start, args.length)
    else:
        spec = (
            read_arrays(args.prompts)
            if args.prompts.suffix == ".npz"
            else json.loads(args.prompts.read_text(encoding="utf8"))
        )
        media_clip(source_images(args.source), spec, args.output, keep_source=args.keep_source)
    print(f"Prepared {args.output}")


if __name__ == "__main__":
    main()
