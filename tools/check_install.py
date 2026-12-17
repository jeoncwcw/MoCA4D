"""Run local end-to-end checks with the reference EMA and DA3 files."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, default=ROOT / "ckpts", help="Local checkpoint directory"
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--training", action="store_true", help="Include forward/backward updates")
    args = p.parse_args()
    weights = args.root.resolve()
    device = ["--device", args.device]

    def run(*cmd):
        subprocess.run([sys.executable, "-m", "moca4d", *map(str, cmd)], check=True, cwd=ROOT)

    run("weights", "--root", weights, "verify", "--encoder")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        cache = root / "hot3d.pt"
        common = ["--clip", "assets/hot3d"]
        run(
            "cache",
            *common,
            "--encoder",
            weights / "da3",
            "--precision",
            "fp32",
            "--output",
            cache,
            *device,
        )
        net = ["--observation", weights / "ema_18535.pt", "--motion", weights / "ema_05000.pt"]
        for method in ["star", "dynamic-kf-size"]:
            pred = root / f"{method}.npz"
            run(
                "infer",
                *common,
                "--features",
                cache,
                "--filter",
                method,
                *net,
                *device,
                "--dense",
                "--output",
                pred,
            )
            with np.load(pred, allow_pickle=False) as d:
                if d["corners"].shape != (3, 7, 8, 3) or not np.isfinite(d["corners"]).all():
                    raise RuntimeError("Missing predicted cuboids")
                np.testing.assert_array_equal(d["frame"][d["score_mask"]], [36])
                np.testing.assert_allclose(
                    d["world_from_camera"][1:] @ d["A"], d["world_from_camera"][:-1], atol=1e-6
                )
            report = root / f"{method}.json"
            run("evaluate", *common, "--predictions", pred, "--output", report)
            data = json.loads(report.read_text())["datasets"]["custom"]
            if (data["events"], data["motion_pairs"]) != (3, 0):
                raise RuntimeError("Unexpected evaluation coverage")
        if args.training:
            manifest = root / "check.json"
            manifest.write_text(
                json.dumps([dict(clip=str(ROOT / "assets/hot3d"), features=cache.name)])
            )
            for branch in ["observation", "motion"]:
                base = [
                    "train",
                    branch,
                    "--manifest",
                    manifest,
                    "--steps",
                    "1",
                    "--horizon",
                    "2",
                    *device,
                ]
                initial = root / f"{branch}.pt"
                run(*base, "--output", initial)
                run(
                    *base,
                    "--stage",
                    "adapt",
                    "--init",
                    initial,
                    "--output",
                    root / f"{branch}-adapt.pt",
                )
    print("Installation checks passed.")


if __name__ == "__main__":
    main()
