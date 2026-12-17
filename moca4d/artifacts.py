"""Small shared file helpers. A failed write must never masquerade as a complete run."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
        part = Path(handle.name)
    try:
        yield part
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def save_npz(path, **arrays):
    if Path(path).suffix != ".npz":
        raise ValueError("Use an .npz output path")
    with atomic_output(path) as tmp:
        np.savez_compressed(tmp, **arrays)


def save_json(path, obj):
    with atomic_output(path) as tmp:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def read_manifest(path):
    path = Path(path)
    rows = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} must be a nonempty JSON list")
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("clip"), str):
            raise ValueError(f"Manifest entry {i} needs a clip path")
        for key in ("clip", "features", "flow", "predictions"):
            if key in row:
                row[key] = (path.parent / row[key]).resolve()
    return rows


def save_manifest(path, rows):
    if not rows:
        raise ValueError("No valid clips found")
    parent = Path(path).resolve().parent
    items = [
        {k: os.path.relpath(v, parent) if isinstance(v, Path) else v for k, v in row.items()}
        for row in rows
    ]
    save_json(path, items)
