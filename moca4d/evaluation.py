"""Evaluate tracking, single-frame lifting or rigid motion on a clip or manifest."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .artifacts import read_manifest, save_json, save_npz
from .data import Clip, read_arrays
from .inference import Predictor, add_options
from .metrics import (
    camera_rotations,
    lifting_metrics,
    motion_steps,
    object_rotation_error,
    score_track,
    scored_dynamic,
)
from .motion_iou import cuboid_iou_3d

METRICS = {
    "tracking": ("iou3d", "ce_m", "cme_m_s", "rme_deg_s"),
    "observation": ("iou3d", "pag_uv_px", "pag_depth_pct", "nhd", "ce_m"),
    "motion": ("iou3d", "epe3d_m", "mte_m", "object_re_deg", "ce_m"),
}


def mean_or_none(items):
    values = [x for x in items if x is not None]
    return float(np.mean(values)) if values else None


class Scores:
    """Accumulate per-object sums across segments without joining motion across gaps."""

    def __init__(self, task, subset):
        self.task = task
        self.subset = subset
        self.objects = {}
        self.intervals = defaultdict(list)
        self.dynamic = set()
        self.methods = set()
        self.fields = METRICS[task]

    def register(self, dataset, recording, obj, times, moving=False):
        key = (dataset, recording, str(obj))
        begin, end = int(times[0]), int(times[-1])
        if any(begin <= b and a <= end for a, b in self.intervals[key]):
            raise ValueError(f"Repeated object-time interval for {key}. Use disjoint clips.")
        self.intervals[key].append((begin, end))
        if moving:
            self.dynamic.add(key)
        return self.objects.setdefault(
            key, dict(count=0, pairs=0, fallback=0, sums=defaultdict(float), n=defaultdict(int))
        )

    def add(self, obj, event, fallback=False):
        obj["count"] += 1
        obj["pairs"] += int("cme_m_s" in event)
        obj["fallback"] += int(fallback)
        for name, value in event.items():
            if not np.isfinite(value):
                raise ValueError(f"Non-finite {name}")
            obj["sums"][name] += float(value)
            obj["n"][name] += 1

    def summarize(self):
        if len(self.methods) > 1:
            raise ValueError("Cannot combine different filters or protocols in one report")
        if not self.objects:
            raise ValueError("No input objects")
        out = {}
        for dataset in sorted({k[0] for k in self.objects}):
            per_recording = defaultdict(list)
            totals = dict(objects=0, events=0, motion_pairs=0, fallbacks=0)
            sums, counts = defaultdict(float), defaultdict(int)
            for key, obj in self.objects.items():
                if key[0] != dataset or (self.subset == "dynamic" and key not in self.dynamic):
                    continue
                if not obj["count"]:
                    continue
                totals["objects"] += 1
                totals["events"] += obj["count"]
                totals["motion_pairs"] += obj["pairs"]
                totals["fallbacks"] += obj["fallback"]
                if self.task == "motion" and obj.get("corner_errors"):
                    # The temporal median includes every scored run of this object.
                    obj["sums"]["mte_m"] = float(np.median(obj["corner_errors"], axis=0).mean())
                    obj["n"]["mte_m"] = 1
                value = {}
                for f in self.fields:
                    n = obj["n"][f]
                    value[f] = obj["sums"][f] / n if n else None
                    sums[f] += obj["sums"][f]
                    counts[f] += n
                per_recording[key[1]].append(value)
            rec = {
                k: {f: mean_or_none(v[f] for v in values) for f in self.fields}
                for k, values in per_recording.items()
            }
            macro = {f: mean_or_none(r[f] for r in rec.values()) for f in self.fields}
            micro = {f: sums[f] / counts[f] if counts[f] else None for f in self.fields}
            out[dataset] = dict(
                **totals,
                recordings=len(rec),
                recording_mean=macro,
                pooled=micro,
                per_recording=rec,
            )
        return dict(
            task=self.task,
            method=next(iter(self.methods), None),
            subset=self.subset,
            datasets=out,
        )


def evaluate_track(scores, clip, result, dataset, recording, full_history=False):
    y = clip.targets("motion")
    if "clip_key" in result and str(result["clip_key"]) != clip.cache_key():
        raise ValueError("Prediction fingerprint differs from the evaluation clip")
    if not np.array_equal(result["object_id"], clip.ids):
        raise ValueError("Missing or reordered prediction track IDs")
    frames = np.asarray(result["frame"])
    if (
        frames.ndim != 1
        or frames.dtype.kind not in "iu"
        or (np.diff(frames.astype(np.int64)) <= 0).any()
    ):
        raise ValueError("Prediction frame IDs must be strictly increasing integers")
    if not np.isin(frames, clip.frames).all():
        raise ValueError("Predicted frame outside clip")
    indices = np.arange(0 if full_history else 6, len(clip.frames), 2)
    if not len(indices):
        raise ValueError("No scored observations after warm-up. Use a longer clip.")
    chosen = np.isin(frames, clip.frames[indices])
    if not np.array_equal(frames[chosen], clip.frames[indices]):
        raise ValueError("Missing predictions at required scoring events")
    if "score_mask" in result and not np.array_equal(result["score_mask"], chosen):
        raise ValueError("The score mask conflicts with this history protocol")
    times = clip.inputs["timestamp_ns"]
    if "timestamp_ns" in result and not np.array_equal(
        result["timestamp_ns"][chosen], times[indices]
    ):
        raise ValueError("Prediction timestamps disagree with the input")
    flags = result.get("fallback", np.zeros((len(clip.ids), len(frames)), bool))
    if (
        flags.shape != (len(clip.ids), len(frames))
        or flags.dtype != bool
        or result["corners"].shape != flags.shape + (8, 3)
    ):
        raise ValueError("Prediction shape mismatch")
    scores.methods.add(str(result.get("method", "archived")))
    shapes = {"center": (3,), "rotation": (3, 3), "size": (3,)}
    has_params = any(k in result for k in shapes)
    if has_params:
        for k, shape in shapes.items():
            if (
                k not in result
                or result[k].shape != (*flags.shape, *shape)
                or not np.isfinite(result[k]).all()
            ):
                raise ValueError("Expected aligned center, rotation and size arrays")
    world_R = y["camera_world"][:, :3, :3] if "camera_world" in y else camera_rotations(y["A"])
    for i, obj in enumerate(y.get("object_uid", clip.ids)):
        moving = scores.subset == "dynamic" and scored_dynamic(y, i, indices, times)
        dest = scores.register(dataset, recording, obj, times, moving)
        events = score_track(
            result["corners"][i, chosen],
            y.get("gt_corners", y["corners"])[i],
            indices,
            y["A"],
            y["B"][i],
            times,
            world_R,
            parameters={k: result[k][i, chosen] for k in shapes} if has_params else None,
        )
        for event, flag in zip(events, flags[i, chosen], strict=True):
            scores.add(dest, event, flag)


@torch.inference_mode()
def evaluate_observation(scores, model, clip, cache, dataset, recording):
    y = clip.targets("observation")
    scores.methods.add("single-frame")
    dest = [
        scores.register(dataset, recording, obj, clip.inputs["timestamp_ns"])
        for obj in clip.ids
    ]
    boxes = torch.as_tensor(clip.inputs["boxes"], dtype=torch.float32, device=model.device)
    for t, taps, mask in model.frames(clip, cache):
        K = clip.inputs["K"][t]
        for i, cub in enumerate(model.observe(taps, boxes[:, t], mask, K)):
            truth = y["gt_corners"][i, t]
            points = cub.corners()
            reference = None
            if "canvas_from_source" in clip.inputs and "source_wh" in clip.inputs:
                reference = (
                    np.linalg.solve(clip.inputs["canvas_from_source"], K),
                    clip.inputs["source_wh"],
                )
            scores.add(dest[i], lifting_metrics(points, truth, K, reference))


@torch.inference_mode()
def evaluate_motion(scores, model, clip, cache, dataset, recording, reset):
    """Seed each run once or periodically and accumulate errors at scored frames."""
    t_count = len(clip.frames)
    if t_count < 2:
        raise ValueError("Rigid motion evaluation needs at least two frames")
    y = clip.targets("motion")
    scores.methods.add(f"reset-{reset}" if reset else "full-rollout")
    valid = clip.inputs.get("pair_valid", np.ones((len(clip.ids), t_count - 1), bool))
    steps = [[] for _ in range(t_count - 1)]
    dest = {}
    for i, obj in enumerate(y.get("object_uid", clip.ids)):
        if not valid[i].any():
            continue
        dest[i] = scores.register(dataset, recording, obj, clip.inputs["timestamp_ns"])
        for t, seed, scored in motion_steps(valid[i], reset):
            steps[t].append((i, seed, scored))

    prev = old_mask = None
    boxes = torch.as_tensor(clip.inputs["boxes"], dtype=torch.float32, device=model.device)
    points = np.zeros((len(clip.ids), 8, 3), np.float32)
    centers = np.zeros((len(clip.ids), 3), np.float32)
    for frame, taps, mask in model.frames(clip, cache):
        t = frame - 1
        if frame and steps[t]:
            active = [i for i, _, _ in steps[t]]
            seeds = [i for i, first, _ in steps[t] if first]
            if seeds:
                points[seeds] = y["corners"][seeds, t]
                centers[seeds] = points[seeds].mean(1)
            ctx = model.motion.encode_pairs(prev, taps[0], old_mask, mask)
            transform, B = model.transport(
                ctx, boxes[active, t], boxes[active, frame], centers[active]
            )
            transform = transform.astype(np.float32)
            R, delta = transform[:, :3, :3], transform[:, :3, 3]
            points[active] = points[active] @ R.swapaxes(1, 2) + delta[:, None]
            centers[active] = (R @ centers[active, :, None])[..., 0] + delta
            for j, (i, _, scored) in enumerate(steps[t]):
                if not scored:
                    continue
                truth = y["corners"][i, frame]
                errors = np.linalg.norm(points[i].astype(np.float64) - truth, axis=-1)
                dest[i].setdefault("corner_errors", []).append(errors)
                scores.add(
                    dest[i],
                    dict(
                        iou3d=cuboid_iou_3d(points[i], truth),
                        epe3d_m=errors.mean(),
                        ce_m=np.linalg.norm(
                            points[i].astype(np.float64).mean(0) - truth.mean(0)
                        ),
                        object_re_deg=object_rotation_error(B[j, :3, :3], y["B"][i, t, :3, :3]),
                    ),
                )
        prev, old_mask = taps[0], mask


def main(argv=None):
    p = argparse.ArgumentParser(prog="moca4d evaluate", description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--clip", type=Path)
    group.add_argument("--manifest", type=Path)
    p.add_argument("--features", type=Path)
    p.add_argument(
        "--predictions", type=Path, help="Score a saved track without loading weights"
    )
    p.add_argument("--save-predictions", type=Path, help="Directory for fresh tracking outputs")
    p.add_argument("--task", choices=tuple(METRICS), default="tracking")
    p.add_argument("--subset", choices=("all", "dynamic"), default="all")
    p.add_argument(
        "--full-history",
        action="store_true",
        help="Score archived predictions with valid history before the excerpt",
    )
    p.add_argument(
        "--reset", type=int, default=8, help="GT reset period for motion only, 0 disables"
    )
    p.add_argument("--output", type=Path, required=True)
    add_options(p)
    args = p.parse_args(argv)
    if args.manifest and (args.features or args.predictions):
        p.error("Give features/predictions per clip in the manifest")
    if args.reset < 0:
        p.error("Reset period cannot be negative")
    rows = (
        read_manifest(args.manifest)
        if args.manifest
        else [dict(clip=args.clip, features=args.features, predictions=args.predictions)]
    )
    archived = [bool(r.get("predictions")) for r in rows]
    if any(archived) and not all(archived):
        p.error("Use either predictions for every row or fresh inference throughout")
    if args.full_history and not all(archived):
        p.error("Full history is only valid for archived predictions")
    if args.task != "tracking" and (
        any(archived) or args.subset != "all" or args.save_predictions
    ):
        p.error("Only tracking uses saved predictions or the dynamic subset")
    if any(archived) and args.save_predictions:
        p.error("Cannot save fresh predictions in archive mode")
    if args.output.suffix != ".json":
        p.error("Use a .json report path")
    scores = Scores(args.task, args.subset)
    branches = ("observation", "motion") if args.task == "tracking" else (args.task,)
    model = None if all(archived) else Predictor(args, branches=branches)
    for i, row in enumerate(rows):
        clip = Clip(row["clip"])
        dataset = str(row.get("dataset", "custom"))
        recording = str(row.get("recording", clip.root.name))
        cache = row.get("features")
        if args.task == "tracking":
            if row.get("predictions"):
                result = read_arrays(row["predictions"])
            else:
                result = model.track(clip, cache, method=args.filter)
                if args.save_predictions:
                    save_npz(args.save_predictions / f"{i:06d}.npz", **result)
            evaluate_track(scores, clip, result, dataset, recording, args.full_history)
        elif args.task == "observation":
            evaluate_observation(scores, model, clip, cache, dataset, recording)
        else:
            evaluate_motion(scores, model, clip, cache, dataset, recording, args.reset)
    report = scores.summarize()
    if args.task == "tracking":
        report["history"] = "prior excerpt" if args.full_history else "cold start"
    save_json(args.output, report)
    for dataset, group in report["datasets"].items():
        print(
            dataset,
            f"{group['objects']} objects, {group['events']} events, "
            f"{group['motion_pairs']} motion pairs",
            json.dumps(group["recording_mean"]),
        )


if __name__ == "__main__":
    main()
