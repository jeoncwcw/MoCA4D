"""Project a prediction archive onto the aligned source frames or the model canvas."""

import argparse
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from .artifacts import atomic_output
from .data import Clip, read_arrays

EDGES = [(a, a ^ bit) for a in range(8) for bit in (1, 2, 4) if a < (a ^ bit)]
COLORS = [(65, 246, 200), (125, 199, 255), (255, 212, 91), (252, 154, 213)]  # RGB
PRIOR = (255, 159, 72)


def wireframe(rgb, points, K, color, dashed=False):
    import cv2

    uvz = points @ K.T
    height, width = rgb.shape[:2]
    weight = max(2, round(width / 480))
    segments = []
    for a, b in EDGES:
        edge = uvz[[a, b]].copy()
        if edge[:, 2].max() <= 1e-4:
            continue
        # Clip to the near plane before the perspective division.
        j = int(edge[:, 2].argmin())
        if edge[j, 2] < 1e-4:
            edge[j] += (edge[1 - j] - edge[j]) * (
                (1e-4 - edge[j, 2]) / (edge[1 - j, 2] - edge[j, 2])
            )
        uv = np.clip(np.rint(edge[:, :2] / edge[:, 2:]), -1e7, 1e7).astype(int)
        ok, a, b = cv2.clipLine((0, 0, width, height), tuple(uv[0]), tuple(uv[1]))
        if not ok:
            continue
        if dashed:
            diff = np.subtract(b, a)
            count = max(1, round(np.linalg.norm(diff) / (weight * 5)))
            for i in range(count):
                first = np.rint(a + diff * (i / count)).astype(int)
                last = np.rint(a + diff * ((i + 0.56) / count)).astype(int)
                segments.append((tuple(first), tuple(last)))
        else:
            segments.append((a, b))
    for tone, depth in [((15, 35, 43), weight + 2), (color, weight)]:
        for a, b in segments:
            cv2.line(rgb, a, b, tone, depth, cv2.LINE_AA)


def projected(clip, result, prior=False, canvas=False):
    if "clip_key" in result and str(result["clip_key"]) != clip.cache_key():
        raise ValueError("Prediction archive belongs to a different clip")
    if not np.array_equal(result["object_id"], clip.ids):
        raise ValueError("Prediction IDs must match the input track order")
    if prior and (
        not np.array_equal(result["frame"], clip.frames) or not {"A", "B"}.issubset(result)
    ):
        raise ValueError("Showing the motion prior requires dense output with transforms")
    time = {f: i for i, f in enumerate(clip.frames)}
    native = not canvas and (clip.root / "source").is_dir()
    for j, frame in enumerate(result["frame"]):
        t = time[frame]
        K = clip.inputs["K"][t]
        if native:
            with Image.open(clip.root / "source" / f"{frame:03d}.jpg") as src:
                rgb = np.array(src.convert("RGB"))
            if tuple(clip.inputs["source_wh"]) != (rgb.shape[1], rgb.shape[0]):
                raise ValueError("Source frame size differs from calibration")
            K = np.linalg.solve(clip.inputs["canvas_from_source"], K)
        else:
            rgb = np.array(clip.image(t))
        for i, corners in enumerate(result["corners"][:, j]):
            if prior and t > 0 and t % 2 == 0:
                m = result["A"][t - 1] @ result["B"][i, t - 1]
                pred = result["corners"][i, j - 1] @ m[:3, :3].T + m[:3, 3]
                wireframe(rgb, pred, K, PRIOR, dashed=True)
            wireframe(rgb, corners, K, COLORS[i % len(COLORS)])
        yield rgb


@contextmanager
def writer(path, width, height, fps):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("MP4 export requires ffmpeg on PATH. Use .png for a contact sheet.")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        f"{fps:.9g}",
        "-i",
        "-",
        "-an",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "medium",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            yield proc.stdin
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("FFmpeg could not write H.264 output")


def render(clip, result, output, *, prior=False, canvas=False, fps=None):
    frames = projected(clip, result, prior, canvas)
    count = len(result["frame"])
    if not count:
        raise ValueError("No predicted frames to render")
    suffix = output.suffix.lower()
    with atomic_output(output) as part:
        if suffix == ".mp4":
            if fps is None:
                times = clip.inputs["timestamp_ns"][
                    np.searchsorted(clip.frames, result["frame"])
                ]
                fps = (count - 1) * 1e9 / float(times[-1] - times[0]) if count > 1 else 1.0
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("Expected positive fps")
            first = next(frames)
            with writer(part, first.shape[1], first.shape[0], fps) as stream:
                stream.write(first.tobytes())
                for rgb in frames:
                    stream.write(rgb.tobytes())
        elif suffix in (".jpg", ".png"):
            selected = set(np.linspace(0, count - 1, min(count, 4), dtype=int))
            tiles = [Image.fromarray(v) for j, v in enumerate(frames) if j in selected]
            w, h = tiles[0].size
            strip = Image.new("RGB", ((w + 4) * len(tiles) - 4, h), "#f6f7f8")
            for j, tile in enumerate(tiles):
                strip.paste(tile, (j * (w + 4), 0))
            strip.save(part, quality=95)
        else:
            raise ValueError("Choose .mp4, .png or .jpg output")


def main(argv=None):
    p = argparse.ArgumentParser(prog="moca4d render", description=__doc__)
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prior", action="store_true", help="Draw dashed motion priors at updates")
    p.add_argument(
        "--canvas", action="store_true", help="Force 518x518 instead of source images"
    )
    p.add_argument(
        "--fps", type=float, help="Constant playback rate, defaults to mean sample rate"
    )
    args = p.parse_args(argv)
    render(
        Clip(args.clip),
        read_arrays(args.predictions),
        args.output,
        prior=args.prior,
        canvas=args.canvas,
        fps=args.fps,
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
