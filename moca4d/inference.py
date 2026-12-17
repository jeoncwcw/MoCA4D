"""Causal tracking with Star (paper default) or the experimental demo filter."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .artifacts import save_npz
from .backbone import features, load_encoder
from .cache import open_cache
from .cuboids import decode_full
from .data import Clip
from .models import load_weights, motion_branch, observation_branch
from .star import Cuboid, StarTrack
from .weights import MOTION, OBSERVATION

FILTERS = ("star", "dynamic-kf-size", "camera-only")


def add_options(parser):
    parser.add_argument("--encoder", type=Path, default=Path("ckpts/da3"))
    parser.add_argument("--observation", type=Path, default=Path("ckpts") / OBSERVATION)
    parser.add_argument("--motion", type=Path, default=Path("ckpts") / MOTION)
    parser.add_argument("--filter", choices=FILTERS, default="star")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def cpu(x):
    return x.detach().cpu().double().numpy()


class Predictor:
    """Reuse model parameters across clips. All tracking state belongs to one call."""

    def __init__(self, args, *, branches=("observation", "motion")):
        self.device = args.device
        self.encoder_path = args.encoder
        self.encoder = None
        if "observation" in branches:
            self.observation = (
                load_weights(observation_branch(), args.observation).to(self.device).eval()
            )
        if "motion" in branches:
            self.motion = load_weights(motion_branch(), args.motion).to(self.device).eval()

    def frames(self, clip, cache_path=None):
        cache = open_cache(clip, cache_path) if cache_path else None
        if cache is None and self.encoder is None:
            self.encoder = load_encoder(self.encoder_path, self.device)
        for t in range(len(clip.frames)):
            if cache is None:
                taps = features(self.encoder, clip.normalized_rgb(t, self.device))
            else:
                maps = cache[t].to(self.device, dtype=torch.float32)
                taps = [m[None] for m in maps.unbind()]
            mask = torch.as_tensor(clip.inputs["valid_mask"][t : t + 1], device=self.device)
            yield t, taps, mask

    def observe(self, taps, boxes, mask, intrinsics):
        n = len(boxes)
        k = torch.as_tensor(intrinsics, device=self.device, dtype=torch.float32).expand(
            n, -1, -1
        )
        out = self.observation(
            [x.expand(n, -1, -1) for x in taps], boxes, mask.expand(n, -1, -1), k
        )
        decoded = decode_full(out["raw"], {"boxes": boxes, "K_canvas": k})
        return [
            Cuboid(
                cpu(decoded["center"][i]),
                cpu(decoded["rotation"][i]),
                cpu(decoded["dims"][i, [1, 2, 0]]),
            )
            for i in range(n)
        ]

    def transport(self, ctx, prev_box, box, centers):
        n = len(centers)
        a, b, _ = self.motion.forward_encoded(
            ctx,
            prev_box.expand(n, -1),
            box.expand(n, -1),
            previous_center=torch.as_tensor(centers, device=self.device, dtype=torch.float32),
        )
        return cpu(a @ b), cpu(b)

    @torch.inference_mode()
    def track(self, clip, cache_path=None, *, method="star", dense=False):
        """Maintain an independent, center-conditioned rollout for each Star candidate."""
        if method not in FILTERS:
            raise ValueError(f"Unknown filter {method}")
        if "pair_valid" in clip.inputs and not clip.inputs["pair_valid"].all():
            raise ValueError("Split a motion scene into visible runs before tracking")
        total, n = len(clip.frames), len(clip.ids)
        if total < 7 and not dense:
            raise ValueError(
                "Four observations require seven frames. Use --dense for a shorter clip."
            )
        kf = method == "dynamic-kf-size"
        if kf:
            from .filters import DynamicKF
        states = [None if kf else StarTrack() for _ in clip.ids]
        boxes = torch.as_tensor(clip.inputs["boxes"], device=self.device, dtype=torch.float32)
        C = np.broadcast_to(np.eye(4), (total, 4, 4)).copy()
        A = C[1:].copy()
        B = np.broadcast_to(np.eye(4), (n, total - 1, 4, 4)).copy()
        corners = np.empty((n, total, 8, 3))
        centers = np.empty((n, total, 3))
        rotations = np.empty((n, total, 3, 3))
        sizes = np.empty((n, total, 3))
        observations = np.empty((n, (total + 1) // 2, 8, 3))
        fallback = np.zeros((n, total), dtype=bool)
        previous = previous_mask = None
        for t, taps, mask in self.frames(clip, cache_path):
            K = clip.inputs["K"][t]
            obs = [None] * n
            if t % 2 == 0:
                obs = self.observe(taps, boxes[:, t], mask, K)
                observations[:, t // 2] = np.stack([o.corners() for o in obs])
            ctx = None
            if t:
                ctx = self.motion.encode_pairs(previous, taps[0], previous_mask, mask)
                A[t - 1] = cpu(ctx["A"][0])
                C[t] = C[t - 1] @ np.linalg.inv(A[t - 1])
            for i, state in enumerate(states):
                # Star calls this on every surviving center in the same forward pass.
                # Only the transform of the newest state is exported as the dense path.
                def propagate(centers, t=t, i=i, ctx=ctx):
                    if method == "camera-only":
                        return np.broadcast_to(A[t - 1], (len(centers), 4, 4))
                    motion, residual = self.transport(
                        ctx, boxes[i, t - 1], boxes[i, t], centers
                    )
                    B[i, t - 1] = residual[-1]
                    return motion

                if kf:
                    if t == 0:
                        states[i] = DynamicKF(obs[i], K)
                    else:
                        transition = propagate(state.cur.center[None])[0]
                        state.step(transition, obs[i], K)
                    current = states[i].cur
                else:
                    refined = state.step(obs[i], propagate)
                    current = refined if refined is not None else state.history[-1][1]
                    fallback[i, t] = state.fallback
                corners[i, t] = current.corners()
                centers[i, t] = current.center
                rotations[i, t] = current.rotation
                sizes[i, t] = current.size
            previous, previous_mask = taps[0], mask
        if not np.isfinite(corners).all() or not np.isfinite(C).all():
            raise FloatingPointError("Nonfinite track or camera transform")
        idx = np.arange(total)
        score = (idx >= 6) & (idx % 2 == 0)
        sel = idx if dense else idx[score]
        return dict(
            method=np.array(method),
            frame=clip.frames[sel],
            object_id=clip.ids,
            corners=corners[:, sel],
            center=centers[:, sel],
            rotation=rotations[:, sel],
            size=sizes[:, sel],
            score_mask=score[sel],
            fallback=fallback[:, sel],
            timestamp_ns=clip.inputs["timestamp_ns"][sel],
            raw_frame=clip.frames,
            observation_frame=clip.frames[::2],
            observations=observations,
            A=A,
            B=B,
            world_from_camera=C,
            clip_key=np.array(clip.cache_key()),
        )


def main(argv=None):
    p = argparse.ArgumentParser(prog="moca4d infer", description=__doc__)
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument(
        "--features", type=Path, help="Use a matching DA3 cache instead of RGB encoding"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--dense", action="store_true", help="Include warm-up and intermediate frames"
    )
    add_options(p)
    args = p.parse_args(argv)
    clip = Clip(args.clip)
    result = Predictor(args).track(clip, args.features, method=args.filter, dense=args.dense)
    save_npz(args.output, **result)
    print(
        f"{args.filter} | {len(clip.ids)} tracks | {len(result['frame'])} output frames | "
        f"{result['score_mask'].sum()} full-history frames | {args.output}"
    )


if __name__ == "__main__":
    main()
