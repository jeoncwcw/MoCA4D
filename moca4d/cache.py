"""Compute or reuse frozen DA3 patch features with a clip content fingerprint."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .artifacts import atomic_output, read_manifest, save_manifest
from .backbone import features, load_encoder
from .data import Clip
from .weights import DA3_REVISION


class OnDemandFeatures:
    """Encode only the object frame or raw-frame window drawn for the current sample."""

    def __init__(self, clip, encoder, device):
        self.clip = clip
        self.encoder = encoder
        self.device = device

    @torch.no_grad()
    def observation(self, index):
        x = self.clip.normalized_rgb(index, self.device)
        return features(self.encoder, x)

    @torch.no_grad()
    def motion(self, window):
        start, end, step = window.indices(len(self.clip.frames))
        return torch.cat([self.observation(t)[0] for t in range(start, end, step)], dim=0)


def open_cache(clip, path):
    cache = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if cache.get("encoder", DA3_REVISION) != DA3_REVISION:
        raise ValueError(f"Unexpected encoder revision in {path}")
    if cache["clip_key"] != clip.cache_key():
        raise ValueError(f"Cache belongs to a different clip or inputs changed: {path}")
    taps = cache["taps"]
    if (
        not torch.equal(cache["frames"], torch.as_tensor(clip.frames))
        or taps.shape != (len(clip.frames), 4, 1369, 1024)
        or taps.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError(f"Expected four DA3 feature maps per frame in {path}")
    return taps


@torch.inference_mode()
def write_cache(clip, encoder, output, device, dtype=torch.bfloat16):
    """Stream to a temporary mapping. Long videos need room for two copies on disk."""
    shape = (len(clip.frames), 4, 1369, 1024)
    key = clip.cache_key()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        n = len(clip.frames) * 4 * 1369 * 1024
        taps = torch.from_file(str(Path(tmp) / "taps"), shared=True, size=n, dtype=dtype).view(
            shape
        )
        for t in range(len(clip.frames)):
            row = features(encoder, clip.normalized_rgb(t, device))
            for j, value in enumerate(row):
                taps[t, j].copy_(value[0])
        if clip.cache_key() != key:
            raise RuntimeError("The input changed while encoding")
        with atomic_output(output) as part:
            torch.save(
                dict(
                    clip_key=key,
                    frames=torch.as_tensor(clip.frames),
                    taps=taps,
                    encoder=DA3_REVISION,
                ),
                part,
            )
        del taps


def main(argv=None):
    p = argparse.ArgumentParser(prog="moca4d cache", description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--clip", type=Path)
    src.add_argument("--manifest", type=Path)
    p.add_argument("--encoder", type=Path, default=Path("ckpts/da3"))
    p.add_argument(
        "--output", required=True, type=Path, help=".pt for a clip, .json for a manifest"
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    args = p.parse_args(argv)
    if args.output.suffix != (".json" if args.manifest else ".pt"):
        p.error("Use .pt for a clip or .json for a manifest")
    if args.manifest and args.manifest.resolve() == args.output.resolve():
        p.error("Use a new manifest for cached clips")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    rows = read_manifest(args.manifest) if args.manifest else [{"clip": args.clip}]
    encoder = None
    for i, row in enumerate(rows, 1):
        clip = Clip(row["clip"])
        path = args.output
        if args.manifest:
            path = args.output.with_suffix("") / (clip.cache_key() + f"-{args.precision}.pt")
        if path.exists():
            if open_cache(clip, path).dtype != dtype:
                raise ValueError("Existing cache has a different precision. Select a new path.")
        else:
            if encoder is None:
                encoder = load_encoder(args.encoder, args.device)
            write_cache(clip, encoder, path, args.device, dtype)
        row["features"] = path.resolve()
        print(f"[{i}/{len(rows)}] {path}", flush=True)
    if args.manifest:
        save_manifest(args.output, rows)


if __name__ == "__main__":
    main()
