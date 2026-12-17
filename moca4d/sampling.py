"""Deterministic schedules for branch pretraining, adaptation and short local runs."""

import hashlib
import itertools
import json
import math
import random
from bisect import bisect_right
from collections import defaultdict

import numpy as np
import torch

# Adaptation quotas are rounded across each training budget before shuffling.
REAL_MIX = {"hot3d": 20, "hoi4d": 12, "av2": 20, "vkitti2": 8}
SOURCE = {"observation": "omni3d", "motion": "movi-f"}
EPOCHS = {
    ("observation", "pretrain"): 8,
    ("motion", "pretrain"): 25,
    ("observation", "adapt"): 5,
    ("motion", "adapt"): 10,
}
ADAPT_UPDATES = {"observation": 3707, "motion": 500}


def adaptation_order(observation, seed):
    """The initial five motion epochs were followed by one-epoch extensions."""
    source = "omni3d" if observation else "movi-f"
    mixture = {**REAL_MIX, source: 40}
    # Preserve the sort order of the dataset labels used to build the draw.
    groups = ["av2", "hoi4d", "hot3d", source, "vkitti2"]

    def block(size):
        quota = {k: n * size // 100 for k, n in mixture.items()}
        remainder = sorted(groups, key=lambda k: -(mixture[k] * size % 100))
        for k in remainder[: size - sum(quota.values())]:
            quota[k] += 1
        order = [k for k in groups for _ in range(quota[k])]
        random.Random(seed).shuffle(order)
        return order

    return block(18535) if observation else block(2500) + block(500) * 5


def _digest(items):
    data = json.dumps(items, separators=(",", ":")).encode()
    return hashlib.sha256(data)


def feedback_mode(seed, exposure, scene, obj, probability):
    """Choose teacher or self conditioning once per object for all visible segments."""
    key = [seed, int(exposure), str(scene), int(obj), "sf20_track_v1"]
    u = int.from_bytes(_digest(key).digest()[:8], "big") / 2**64
    return u < probability


def scene_order(count, seed, epoch):
    order = list(range(count))
    random.Random(_digest([seed, epoch, "scene_order_v1"]).hexdigest()).shuffle(order)
    return order


class Schedule:
    """Every rank sees the same global sequence, including a small last pretraining batch."""

    def __init__(self, rows, args):
        self.rows = rows
        self.seed = (
            args.seed
            if args.seed is not None
            else (20261104 if args.stage == "adapt" and args.recipe == "paper" else 42)
        )
        self.branch = args.branch
        self.obs = args.branch == "observation"
        self.adapt = args.stage == "adapt"
        self.paper = args.recipe == "paper"
        self.batch = args.batch_size or ((144 if self.obs else 32) if self.paper else 1)
        self.max_objects = args.max_objects or (
            4 if self.adapt or not self.paper else 2**31 - 1
        )
        self.horizon = args.horizon or (23 if self.paper else 8)
        self.mix = {**REAL_MIX, SOURCE[self.branch]: 40}
        self.pool = defaultdict(list)
        self.cumulative = {}
        self.epoch = None
        self.order = None
        self.names = (
            adaptation_order(self.obs, self.seed) if self.paper and self.adapt else None
        )
        self.shapes = []
        self.scenes = defaultdict(list)
        counts = []
        for i, row in enumerate(rows):
            name = str(row.get("dataset", "custom")).lower()
            if name == "adt" or str(row.get("split", "train")).lower() != "train":
                raise ValueError(
                    "Training manifests must contain only train rows and exclude ADT"
                )
            if "features" not in row and not getattr(args, "encoder", None):
                raise ValueError(
                    "Supply --encoder for uncached training rows or run moca4d cache first."
                )
            if self.paper and ("dataset" not in row or row.get("split") != "train"):
                raise ValueError(
                    "Paper recipes require explicit dataset and train split labels"
                )
            if (
                self.paper
                and not self.obs
                and name in ("movi-f", "vkitti2")
                and "flow" not in row
            ):
                raise ValueError("The paper motion recipe requires flow on MOVi-F and VKITTI2")
            if "objects" in row and "frames" in row:
                n, t = int(row["objects"]), int(row["frames"])
            else:
                with np.load(row["clip"] / "inputs.npz", allow_pickle=False) as x:
                    n, t = x["boxes"].shape[:2]
            if n < 1 or t < (1 if self.obs else 2):
                raise ValueError(f"Clip {i} is too short or empty")
            self.shapes.append((n, t))
            if not self.obs and self.paper and t <= self.horizon:
                raise ValueError(f"Clip {i} needs at least {self.horizon + 1} frames")
            scene = str(row.get("recording", i))
            self.scenes[(name, scene)].append(i)
            counts.append(n * t)
            self.pool[name if self.paper else "custom"].append(i)
        for name, indices in self.pool.items():
            weights = [
                float(
                    rows[i].get(
                        "weight",
                        counts[i] if self.obs else max(1, self.shapes[i][1] - self.horizon),
                    )
                )
                for i in indices
            ]
            if not all(math.isfinite(w) and w > 0 for w in weights):
                raise ValueError("Sampling weights must be positive and finite")
            self.cumulative[name] = list(itertools.accumulate(weights))
        self.scene_rows = list(self.scenes.values())
        self.ends = list(itertools.accumulate(counts))
        self.size = self.ends[-1] if self.obs else len(self.scene_rows)
        if self.paper:
            expected = set(self.mix) if self.adapt else {SOURCE[self.branch]}
            if set(self.pool) != expected:
                raise ValueError(f"Expected these training datasets: {sorted(expected)}")
        self.per_epoch = (
            ADAPT_UPDATES[self.branch] if self.adapt else math.ceil(self.size / self.batch)
        )
        self.total = self.per_epoch * EPOCHS[self.branch, args.stage] if self.paper else 1
        self.steps = args.steps or self.total

    def step_size(self, index):
        if self.paper and not self.adapt:
            return min(self.batch, self.size - (index % self.per_epoch) * self.batch)
        return self.batch

    def dataset(self, index):
        if not self.paper:
            return "custom"
        if not self.adapt:
            return SOURCE[self.branch]
        return self.names[index % len(self.names)]

    def sample(self, index, offset):
        seed = self.seed + index * 1_000_003 + offset
        rng = random.Random(seed)
        if self.paper and not self.adapt:
            epoch, update = divmod(index, self.per_epoch)
            if self.epoch != epoch:
                self.order = (
                    torch.randperm(
                        self.size, generator=torch.Generator().manual_seed(self.seed + epoch)
                    )
                    if self.obs
                    else scene_order(self.size, self.seed, epoch)
                )
                self.epoch = epoch
            unit = int(self.order[update * self.batch + offset])
            if self.obs:
                i = bisect_right(self.ends, unit)
                local = unit - (self.ends[i - 1] if i else 0)
                return (
                    i,
                    divmod(local, self.shapes[i][1]),
                    rng,
                    self.seed + epoch * self.size + unit,
                )
            return rng.choice(self.scene_rows[unit]), None, rng, seed
        if self.paper:
            seed = self.seed + index * 100003 + offset
            rng = random.Random(seed)
        dataset = self.dataset(index)
        i = rng.choices(self.pool[dataset], cum_weights=self.cumulative[dataset], k=1)[0]
        return i, None, rng, seed

    def dynamics(self, index):
        if not self.paper:
            return self.horizon, 1.0, 0.1
        if self.adapt:
            return self.horizon, 0.9 + 0.1 * min(index / 1250, 1.0), 0.1
        phase = min(4, index // (5 * self.per_epoch))
        return self.horizon, (0.0, 0.5, 0.75, 0.9, 1.0)[phase], 0.1

    def feedback_key(self, index, scene):
        if not self.paper:
            return None
        # Adaptation changes the mode each optimizer step using the pretrained policy.
        return (
            42 if self.adapt else self.seed,
            index if self.adapt else index // self.per_epoch,
            scene,
            self.adapt,
        )

    def learning_rates(self, index):
        if self.adapt:
            factor = 0.1 if not self.obs and index >= 4500 else 1.0
            return (2e-5 if self.obs else 3e-5) * factor, 5e-5 * factor
        lr = 1e-4 if self.obs else 5e-5
        if self.paper and self.obs:
            epoch = index // self.per_epoch
            if epoch < 6:
                lr *= 0.1 + 0.9 * min(index, 999) / 999
            else:
                lr = 1e-5 if epoch == 6 else 1e-6
        return lr, lr

    def ema_decay(self, index):
        if self.obs:
            return 0.999
        if self.paper and not self.adapt:
            return min(0.99, index / (index + 1))
        return 0.99
