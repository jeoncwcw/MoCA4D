"""Common output and visibility handling for independently licensed data sources."""

import json
from pathlib import Path

import numpy as np

from ..artifacts import save_npz
from ..data import read_arrays
from ..preparation import media_clip, rigid_targets, runs
from ..prepare import prepare


class Writer:
    def __init__(self, args, root, name=None):
        self.args = args
        self.root = Path(root)
        self.name = (name or args.dataset).lower()
        self.rows = []

    def path(self):
        return self.root / "clips" / f"{len(self.rows):08d}"

    def add(self, path, session, ids, t):
        row = dict(
            dataset=self.name,
            recording=str(session),
            split=self.args.split,
            clip=path,
            objects=len(ids),
            frames=t,
        )
        if (path / "flow.npz").exists():
            row["flow"] = path / "flow.npz"
        self.rows.append(row)

    def sequence(
        self,
        session,
        load,
        boxes,
        K,
        times,
        corners,
        world_from_camera,
        valid,
        *,
        pairs=None,
        object_ids=None,
        object_uids=None,
        flow=None,
        masks=None,
        reliable=None,
    ):
        """Split at time, pose and prompt gaps before selecting training windows."""
        n, t = valid.shape
        K = np.broadcast_to(K, (t, 3, 3))
        ids = np.arange(n) if object_ids is None else np.asarray(object_ids)
        if ids.shape != (n,):
            raise ValueError("Expected N object IDs")
        if len(times) != t or np.any(np.diff(times) <= 0):
            raise ValueError("Timestamps must be ordered and distinct")
        if pairs is None:
            pairs = np.ones((n, t - 1), dtype=bool)
        if t > 1:
            dt = np.diff(times)
            pairs = pairs & (dt <= np.median(dt) * 1.5)
        valid = (
            valid
            & np.isfinite(boxes).all(-1)
            & (boxes[..., 2:] > boxes[..., :2]).all(-1)
            & np.isfinite(corners).all((-1, -2))
            & (corners[..., 2].mean(-1) > 0)
        )
        for begin, end, which in runs(valid, pairs, self.args.minimum_frames):
            sl = slice(begin, end)
            member = ids[which]
            spec = dict(
                canvas=self.name,
                boxes=boxes[which, sl],
                K=K[sl],
                frame=np.arange(begin, end),
                timestamp_ns=times[sl],
                object_id=member,
            )
            flag = None
            if reliable is not None:
                flag = np.asarray(reliable)[which]
                if flag.ndim == 2:
                    flag = flag[:, begin : end - 1]
            target = rigid_targets(
                corners[which, sl], world_from_camera[sl], rotation_reliable=flag
            )

            if object_uids is not None:
                target["object_uid"] = np.asarray(object_uids, dtype=str)[which]

            def extra(dst, H, begin=begin, end=end):
                if masks is not None:
                    if not np.allclose(H, np.eye(3)):
                        raise ValueError(
                            "Masks must already be rectified onto the final canvas"
                        )
                    data = read_arrays(dst / "inputs.npz")
                    data["valid_mask"] = np.stack([masks(k) for k in range(begin, end)])
                    save_npz(dst / "inputs.npz", **data)
                if flow and end - begin >= 2:
                    values, good = zip(
                        *(flow(i, H) for i in range(begin, end - 1)), strict=True
                    )
                    save_npz(
                        dst / "flow.npz",
                        flow=np.asarray(values, np.float32),
                        valid=np.asarray(good, bool),
                    )

            path = self.path()
            media_clip(
                (load(i) for i in range(begin, end)), spec, path, targets=target, extra=extra
            )
            self.add(path, session, member, end - begin)


def recording(writer, source):
    path = source / "metadata.json"
    metadata = json.loads(path.read_text()) if path.is_file() else {}
    group = metadata.get("grouping", {}).get("recording_id") or source.name
    with np.load(source / "annotations.npz", allow_pickle=False) as data:
        valid = data["observation_valid"]
        pairs = data[
            "joint_pair_valid" if "joint_pair_valid" in data else "dynamic_pair_valid"
        ].copy()
        if "clip_ids" in data:
            ids = data["clip_ids"]
            pairs &= ids[:-1] == ids[1:]
        if "temporal_adjacent" in data:
            pairs &= data["temporal_adjacent"]
    for start, end, ids in runs(valid, pairs, writer.args.minimum_frames):
        dest = writer.path()
        prepare(source, dest, ids, start, end - start)
        writer.add(dest, writer.args.recording or group, ids, end - start)
