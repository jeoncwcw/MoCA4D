"""Prepare the 165 prompts for the running dog from a local Pexels 7080212 original."""

import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from moca4d.data import read_arrays
from moca4d.preparation import media_clip
from moca4d.weights import check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path, help="Original 3840 x 2160, 24 fps MP4")
    p.add_argument("--output", type=Path, default=Path("runs/frisbee"))
    p.add_argument(
        "--allow-reencode",
        action="store_true",
        help="Allow a different file hash. Check temporal alignment yourself.",
    )
    args = p.parse_args()
    if not args.allow_reencode:
        check(args.video, "c5d74ffb5b9b3691de9f1b2449996ccde642f2ccf672b52539d60d8fe039425e")
    if not shutil.which("ffmpeg"):
        p.error("Install FFmpeg and make sure ffmpeg is on PATH")
    if args.output.exists():
        p.error(f"{args.output} exists. Reuse it for inference or choose a new --output.")
    prompts = read_arrays(Path(__file__).with_name("frisbee-prompts.npz"))
    with TemporaryDirectory() as tmp:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                "9",
                "-t",
                "11",
                "-threads",
                "3",
                "-i",
                str(args.video.resolve()),
                "-vf",
                "fps=15,scale=1280:720:flags=lanczos",
                "-an",
                "-q:v",
                "1",
                "-threads",
                "3",
                "-start_number",
                "0",
                "-frames:v",
                "165",
                str(Path(tmp) / "%04d.jpg"),
            ],
            check=True,
        )
        paths = sorted(Path(tmp).glob("*.jpg"))
        if len(paths) != 165:
            raise ValueError("Need 165 frames from seconds 9 to 20 of Pexels 7080212")
        images = (cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB) for path in paths)
        media_clip(images, prompts, args.output, keep_source=True)
    print(f"Prepared 165 frames at 15 Hz in {args.output}")


if __name__ == "__main__":
    main()
