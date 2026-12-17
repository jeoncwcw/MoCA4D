"""Fetch and verify pinned public files, or check an existing installation offline."""

import argparse
import hashlib
import sys
from pathlib import Path
from urllib.request import Request, urlopen

from .artifacts import atomic_output

BRANCH_REVISION = "5c39a09648b5ed96448ce47ddd56aa8102b8a56c"
DA3_REVISION = "0e109ae307c5982f319a67cf6f9f99ccdc0ec97c"
DA3_SOURCE = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
ARCHIVE = "da3-upstream.zip"
DA3 = {
    "config.json": "744dcaf53859490ed92fc6cb98d68d3daf624b8c54533aaf604bdb53f06321f5",
    "model.safetensors": "739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64",
    ARCHIVE: "a19b31f64ed11d5c38438ea0f3e0864eecc299044967026749304c3a03dcf053",
}
OBSERVATION = "ema_18535.pt"
MOTION = "ema_05000.pt"
BRANCHES = {
    OBSERVATION: "400df8f2c794fdcc4be29befcd7b5a863c35956ee5961d04b61199e145596be7",
    MOTION: "af768466d3be42f3b4cf3ac54ea2e6e9d269fb70e6082fdf8e94ef558ea9dfed",
}


def check(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See docs/weights.md for setup.")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Expected {expected}, found {digest}.")


def use_da3_source(root):
    """Only import code from the verified archive or an explicitly installed DA3."""
    archive = root / ARCHIVE
    if archive.exists():
        check(archive, DA3[ARCHIVE])
        src = str(archive.resolve() / f"Depth-Anything-3-{DA3_SOURCE}" / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
    try:
        from depth_anything_3.model.dinov2.dinov2 import DinoV2
    except ModuleNotFoundError as exc:
        if exc.name == "depth_anything_3":
            raise RuntimeError("Run `moca4d weights encoder` to set up the DA3 source") from exc
        raise
    return DinoV2


def download_da3(name, dest):
    if name == ARCHIVE:
        url = f"https://codeload.github.com/ByteDance-Seed/Depth-Anything-3/zip/{DA3_SOURCE}"
    else:
        url = (
            f"https://huggingface.co/depth-anything/DA3-LARGE-1.1/resolve/{DA3_REVISION}/{name}"
        )
    download(url, name, dest)


def download_branch(name, dest):
    url = f"https://huggingface.co/jeoncwcw/MoCA4D/resolve/{BRANCH_REVISION}/{name}"
    download(url, name, dest)


def download(url, name, dest):
    from tqdm import tqdm

    with urlopen(Request(url, headers={"User-Agent": "MoCA4D/0.1"}), timeout=120) as stream:
        size = int(stream.headers.get("Content-Length", "0"))
        with (
            dest.open("wb") as f,
            tqdm(total=size or None, unit="B", unit_scale=True, desc=name) as bar,
        ):
            while block := stream.read(1024 * 1024):
                f.write(block)
                bar.update(len(block))


def ensure(root, files, fetch=None):
    for name, expected in files.items():
        dest = root / name
        if not dest.exists() and fetch is not None:
            with atomic_output(dest) as tmp:
                fetch(name, tmp)
                check(tmp, expected)
        else:
            check(dest, expected)
        print(f"SHA-256 OK  {dest}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="moca4d weights", description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("ckpts"))
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("fetch", help="Download and verify both MoCA4D EMA checkpoints")
    sub.add_parser("encoder", help="Fetch and verify the frozen DA3 encoder")
    verify = sub.add_parser("verify", help="Check local MoCA4D EMA files offline")
    verify.add_argument("--encoder", action="store_true", help="Also verify DA3")
    args = parser.parse_args(argv)
    if args.action == "fetch":
        ensure(args.root, BRANCHES, download_branch)
    elif args.action == "encoder":
        ensure(args.root / "da3", DA3, download_da3)
    elif args.action == "verify":
        ensure(args.root, BRANCHES)
        if args.encoder:
            ensure(args.root / "da3", DA3)


if __name__ == "__main__":
    main()
