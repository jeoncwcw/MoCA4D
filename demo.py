"""Check the Star solution and render archived paper predictions on the supplied RGB."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from moca4d.data import Clip, read_arrays
from moca4d.star import Cuboid, fuse

ROOT = Path(__file__).resolve().parent
EDGES = [(i, i ^ bit) for i in range(8) for bit in (1, 2, 4) if i < (i ^ bit)]
COLORS = ["#59ffca", "#ffbf52", "#68bbff", "#ff8acf"]


def render(clip, predictions, output):
    track = {int(oid): i for i, oid in enumerate(clip.ids)}
    frames = {int(f): i for i, f in enumerate(clip.frames)}
    width = 420
    strip = Image.new("RGB", ((width + 4) * len(predictions["frame"]) - 4, width), "white")
    for j, frame in enumerate(predictions["frame"]):
        t = frames[int(frame)]
        image = clip.image(t)
        draw = ImageDraw.Draw(image)
        for oi, oid in enumerate(predictions["object_id"]):
            corners = predictions["corners"][oi, j]
            pixels = corners @ clip.inputs["K"][t].T
            for i, k in EDGES:
                if min(pixels[i, 2], pixels[k, 2]) <= 0:
                    continue
                pts = pixels[[i, k], :2] / pixels[[i, k], 2:3]
                draw.line(
                    [tuple(q) for q in pts], fill=COLORS[track[int(oid)] % len(COLORS)], width=3
                )
        strip.paste(
            image.resize((width, width), Image.Resampling.LANCZOS), (j * (width + 4), 0)
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    strip.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, default=ROOT / "assets/hot3d")
    parser.add_argument(
        "--predictions", type=Path, help="NPZ from infer.py or the supplied paper predictions"
    )
    parser.add_argument("--output", type=Path, default=Path("demo.png"))
    args = parser.parse_args()
    examples = json.loads((ROOT / "assets/star_examples.json").read_text())
    for e in examples:
        boxes = [
            Cuboid(*map(np.asarray, values))
            for values in zip(
                e["candidate_center"], e["candidate_rotation"], e["observation_size"]
            )
        ]
        result = fuse(boxes)
        np.testing.assert_allclose(result.center, e["center"], atol=1e-7, rtol=0)
        np.testing.assert_allclose(result.rotation, e["rotation"], atol=1e-7, rtol=0)
    render(
        Clip(args.clip),
        read_arrays(args.predictions or args.clip / "paper_predictions.npz"),
        args.output,
    )
    print(f"Checked {len(examples)} Star updates. Wrote {args.output}")
