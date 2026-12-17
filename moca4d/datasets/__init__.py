"""Convert recordings or individual shards to portable, split-labelled clip manifests."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from ..artifacts import read_manifest, save_manifest
from .base import Writer, recording


def main(argv=None):
    p = argparse.ArgumentParser(prog="moca4d convert", description=__doc__)
    kinds = p.add_subparsers(dest="dataset", required=True)
    parsers = {}
    for name, label in [
        ("recording", "A common recording directory (rgb.tar and annotations.npz)"),
        ("omni3d", "An Omni3D JSON annotation file"),
        ("movi-f", "An uncompressed MOVi-F TFRecord shard"),
        ("hot3d", "An Aria HOT3D clip tar"),
        ("adt", "An Aria Digital Twin sequence directory"),
        ("hoi4d", "A single rigid-object HOI4D sequence directory"),
        ("vkitti2", "A Virtual KITTI 2 SceneXX/variation directory"),
        ("av2", "An AV2 Sensor log directory"),
    ]:
        cmd = kinds.add_parser(name, help=label)
        parsers[name] = cmd
        cmd.add_argument("source", type=Path, help=label)
        cmd.add_argument("--output", type=Path, required=True, help="A new output directory")
        cmd.add_argument("--split", choices=["train", "val", "test"], required=True)
        if name != "omni3d":
            cmd.add_argument("--minimum-frames", type=int, default=1)
        if name not in ("omni3d", "movi-f"):
            cmd.add_argument("--recording", help="Stable recording ID for aggregation")
        if name in ("omni3d", "movi-f", "hot3d", "adt"):
            cmd.add_argument("--start", type=int, default=0)
            cmd.add_argument("--limit", type=int, default=0, help="0 processes the remainder")
        if name in ("vkitti2", "movi-f"):
            cmd.add_argument("--no-flow", action="store_true", help="Skip flow for evaluation")
        if name in ("hot3d", "adt"):
            cmd.add_argument("--focal-scale", type=float, default=1.0)
        if name in ("omni3d", "av2"):
            cmd.add_argument("--device", default="cuda", help="Device for optional SAM 2.1")
    parsers["recording"].add_argument("--name", required=True, help="Dataset name")
    parsers["omni3d"].add_argument("--image-root", type=Path, required=True)
    parsers["omni3d"].add_argument(
        "--ids", type=Path, help="JSON list of eligible annotation IDs"
    )
    parsers["omni3d"].add_argument(
        "--sam-weights", type=Path, help="Optional SAM 2.1 large weights"
    )
    parsers["movi-f"].add_argument(
        "--fps", type=float, default=12.0, help="Fallback when frame rate is absent"
    )
    parsers["movi-f"].add_argument(
        "--motion-scenes",
        action="store_true",
        help="Keep every visible segment and the full flow field in one row per scene",
    )
    parsers["hot3d"].add_argument("--models-info", type=Path, required=True)
    parsers["hot3d"].add_argument(
        "--model-scale", type=float, default=1.0, help="Model units to meters"
    )
    parsers["hoi4d"].add_argument(
        "--labels", type=Path, help="Defaults to the RGB sequence directory"
    )
    parsers["hoi4d"].add_argument("--intrinsics", type=Path, required=True)
    parsers["vkitti2"].add_argument("--camera", type=int, choices=(0, 1), default=0)
    av = parsers["av2"].add_mutually_exclusive_group(required=True)
    av.add_argument("--prompts", type=Path, help="Timestamped pseudo boxes, see docs/data.md")
    av.add_argument("--sam-weights", type=Path, help="SAM 2.1 small weights")
    merge = kinds.add_parser(
        "merge", help="Combine manifests of the same split and rebase paths"
    )
    merge.add_argument("inputs", type=Path, nargs="+")
    merge.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        p.error(f"Choose a new output path. Already exists: {output}")
    if args.dataset == "merge":
        rows = [r for path in args.inputs for r in read_manifest(path)]
        if len({r.get("split") for r in rows}) != 1 or not rows[0].get("split"):
            p.error("All rows must name the same split")
        if len({r["clip"] for r in rows}) != len(rows):
            p.error("Refusing duplicate clips")
        save_manifest(output, rows)
        print(f"{len(rows)} clips in {output}")
        return
    if (
        min(
            getattr(args, field, 1)
            for field in ("minimum_frames", "fps", "model_scale", "focal_scale")
        )
        <= 0
    ):
        p.error("Minimum frames, frame rate and scales must be positive")
    if min(getattr(args, field, 0) for field in ("start", "limit")) < 0:
        p.error("Start and limit must be nonnegative")
    name = getattr(args, "name", args.dataset)
    if name.lower() == "adt" and args.split == "train":
        p.error("ADT is held out for evaluation")
    if args.dataset == "recording":
        run = recording
    elif args.dataset == "movi-f":
        from .movi import convert as run
    elif args.dataset == "omni3d":
        from .omni import convert as run
    elif args.dataset in ("adt", "hot3d"):
        from .aria import convert as run
    elif args.dataset == "hoi4d":
        from .hoi import convert as run
    elif args.dataset == "av2":
        from .roads import av2 as run
    else:
        from .roads import vkitti as run
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "bundle"
        root.mkdir()
        writer = Writer(args, root, name)
        run(writer, args.source)
        save_manifest(root / "manifest.json", writer.rows)
        root.rename(output)
    print(f"{len(writer.rows)} clips in {output / 'manifest.json'}")
