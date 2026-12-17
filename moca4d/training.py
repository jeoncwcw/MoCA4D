"""Train one branch with deterministic accumulation, EMA and restartable optimizer state."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from .artifacts import atomic_output, read_manifest
from .backbone import load_encoder
from .cache import OnDemandFeatures, open_cache
from .data import Clip, read_arrays
from .models import initialize_pretraining, load_weights, motion_branch, observation_branch
from .objectives import motion_loss, observation_loss
from .sampling import Schedule


def synchronize(model, world):

    if world == 1:
        return
    # Missing branch gradients participate as zero; same collectives on every rank.
    params = [p for p in model.parameters() if p.requires_grad]
    present = torch.tensor(
        [p.grad is not None for p in params], dtype=torch.int32, device=params[0].device
    )
    dist.all_reduce(present)
    active = present.tolist()
    bucket = []
    count = 0

    def flush():
        if not bucket:
            return
        flat = torch.cat([p.grad.reshape(-1) for p in bucket])
        dist.all_reduce(flat)
        offset = 0
        for p in bucket:
            p.grad.copy_(flat[offset : offset + p.numel()].view_as(p))
            offset += p.numel()
        bucket.clear()

    for p, used in zip(params, active):
        if not used:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        if bucket and count + p.numel() > 4000000:
            flush()
            count = 0
        bucket.append(p)
        count += p.numel()
    flush()


def optimizer(model, obs, adapt):
    lr = (2e-5 if obs else 3e-5) if adapt else (1e-4 if obs else 5e-5)
    head_names = (
        ("regression.", "confidence.")
        if obs
        else (
            "base.camera_head.",
            "base.object_head.",
            "base.camera_head_norm.",
            "base.object_head_norm.",
        )
    )
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    groups = [
        dict(params=[p for n, p in params if not n.startswith(head_names)], lr=lr),
        dict(
            params=[p for n, p in params if n.startswith(head_names)], lr=5e-5 if adapt else lr
        ),
    ]
    opt = torch.optim.AdamW(groups, weight_decay=1e-4 if obs else 0.01)
    return opt


def save_torch(path, value):
    with atomic_output(path) as tmp:
        torch.save(value, tmp)


@torch.no_grad()
def update_ema(averaged, model, decay, *, copy_buffers=False, adapt=False):
    parameters = (
        {k for k, _ in model.named_parameters(remove_duplicate=False)} if copy_buffers else None
    )
    for key, value in model.state_dict().items():
        if value.is_floating_point() and (parameters is None or key in parameters):
            if adapt:
                averaged[key].mul_(decay).add_(value, alpha=1.0 - decay)
            else:
                averaged[key].lerp_(value, 1.0 - decay)
        else:
            averaged[key].copy_(value)


def train(args, rank=0, world=1):
    if args.stage == "adapt" and args.init is None and args.resume is None:
        raise ValueError("Adaptation requires --init with pretrained EMA weights, or --resume")
    if args.precision == "bf16" and (
        not args.device.startswith("cuda") or not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("BF16 training requires a supported CUDA GPU")
    if args.output.suffix != ".pt" or (args.state and args.state.suffix != ".pt"):
        raise ValueError("Use .pt files for EMA and optimizer output")
    output = args.output.resolve()
    if args.resume and not args.state:
        args.state = args.resume
    if any(p and p.resolve() == output for p in (args.init, args.resume, args.state)):
        raise ValueError("Keep initialization weights, EMA output and resume state separate")
    if args.state and args.init and args.state.resolve() == args.init.resolve():
        raise ValueError("Use separate paths for initialization and optimizer state")
    rows = read_manifest(args.manifest)
    plan = Schedule(rows, args)
    contract = dict(
        manifest=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        config=hashlib.sha256(Path(__file__).with_name("model.json").read_bytes()).hexdigest(),
        branch=args.branch,
        stage=args.stage,
        seed=plan.seed,
        recipe=args.recipe,
        precision=args.precision,
        batch=plan.batch,
        horizon=plan.horizon,
        max_objects=plan.max_objects,
    )
    if plan.paper:
        contract["recipe_version"] = 2
    encoder = None
    if any("features" not in row for row in rows):
        with (args.encoder / "model.safetensors").open("rb") as f:
            contract["encoder_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        encoder = load_encoder(args.encoder, args.device)
    torch.manual_seed(plan.seed)
    obs = plan.obs
    model = observation_branch() if obs else motion_branch()
    if plan.paper and not plan.adapt and not args.init and not args.resume:
        initialize_pretraining(model, args.branch, plan.seed)
    if args.init:
        load_weights(model, args.init)
    model.to(args.device).train()
    opt = optimizer(model, obs, plan.adapt)
    ema = copy.deepcopy(model.state_dict())
    begin = 0
    if args.resume:
        state = torch.load(args.resume, weights_only=True, map_location="cpu")
        if state["contract"] != contract:
            raise ValueError(
                "Resume contract differs. Check manifest, stage, recipe and settings."
            )
        model.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
        ema = {k: v.to(args.device) for k, v in state["ema"].items()}
        begin = int(state["step"])
        del state
        if begin >= plan.steps:
            raise ValueError(
                "--steps sets the total update count and must exceed the resumed step"
            )
    if rank == 0:
        print(
            json.dumps(dict(**contract, start=begin, updates=plan.steps, world=world)),
            flush=True,
        )
    amp = args.precision == "bf16"
    for index in range(begin, plan.steps):
        count = plan.step_size(index)
        for group, lr in zip(opt.param_groups, plan.learning_rates(index), strict=True):
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        value = torch.zeros((), device=args.device)
        for slot in range(rank, count, world):
            row_id, item, rng, seed = plan.sample(index, slot)
            row = rows[row_id]
            torch.manual_seed(seed)
            clip = Clip(row["clip"])
            if (len(clip.ids), len(clip.frames)) != plan.shapes[row_id]:
                raise ValueError(f"Stale shape at manifest row {row_id}")
            target = clip.targets(args.branch)
            taps = (
                open_cache(clip, row["features"])
                if "features" in row
                else OnDemandFeatures(clip, encoder, args.device)
            )
            inputs = (model, clip, target, taps, rng, args.device)
            if obs:
                loss = observation_loss(
                    *inputs,
                    plan.adapt,
                    item=item,
                    amp=amp,
                    augmentation_seed=seed if plan.paper else None,
                )
            else:
                horizon, probability, weight = plan.dynamics(index)
                allow_flow = not plan.paper or str(row["dataset"]).lower() in (
                    "movi-f",
                    "vkitti2",
                )
                flow = read_arrays(row["flow"]) if allow_flow and "flow" in row else None
                loss = motion_loss(
                    *inputs,
                    horizon,
                    plan.max_objects,
                    flow,
                    amp=amp,
                    self_probability=probability,
                    rollout_weight=weight,
                    recompute=args.recompute or plan.paper,
                    feedback_key=plan.feedback_key(index, row.get("recording", row_id)),
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in row {row_id} at step {index + 1}")
            (loss / count).backward()
            value += loss.detach() / count
            del inputs, taps, loss
        # Losses already use the global denominator, including partial final batches.
        synchronize(model, world)
        if world > 1:
            dist.all_reduce(value)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 0.1 if obs else 1.0, error_if_nonfinite=True
        )
        opt.step()
        update_ema(
            ema,
            model,
            plan.ema_decay(index),
            copy_buffers=plan.paper and not obs and not plan.adapt,
            adapt=plan.paper and plan.adapt,
        )
        step = index + 1
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        step=step,
                        loss=value.item(),
                        examples=count,
                        dataset=plan.dataset(index),
                        grad_norm=norm.item(),
                        lr=[g["lr"] for g in opt.param_groups],
                    )
                ),
                flush=True,
            )
            if args.state and (step % args.save_every == 0 or step == plan.steps):
                save_torch(
                    args.state,
                    dict(
                        contract=contract,
                        step=step,
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        ema=ema,
                    ),
                )
            if step == plan.steps:
                save_torch(args.output, ema)
        if world > 1 and (step % args.save_every == 0 or step == plan.steps):
            dist.barrier()


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return int(value)


def main(argv=None):
    p = argparse.ArgumentParser(prog="moca4d train", description=__doc__)
    p.add_argument("branch", choices=["observation", "motion"])
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument(
        "--encoder", type=Path, help="Frozen DA3 directory for uncached training rows"
    )
    p.add_argument(
        "--output", type=Path, required=True, help="Final EMA state dictionary (.pt)"
    )
    p.add_argument("--recipe", choices=["local", "paper"], default="local")
    p.add_argument("--stage", choices=["pretrain", "adapt"], default="pretrain")
    p.add_argument("--steps", type=positive, help="Total updates including any resumed steps")
    p.add_argument("--batch-size", type=positive, help="Global batch across all ranks")
    p.add_argument("--horizon", type=positive, help="Maximum consecutive frame transitions")
    p.add_argument("--max-objects", type=positive)
    p.add_argument(
        "--seed", type=int, help="Defaults to 20261104 for paper adaptation, 42 otherwise"
    )
    p.add_argument("--precision", choices=["fp32", "bf16"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--recompute", action="store_true", help="Checkpoint motion activations")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--init", type=Path, help="Pretrained branch state dictionary")
    src.add_argument("--resume", type=Path, help="Restore optimizer, parameters, EMA and step")
    p.add_argument("--state", type=Path, help="Write separate restartable training state")
    p.add_argument("--save-every", type=positive, default=500)
    args = p.parse_args(argv)
    if args.precision is None:
        args.precision = (
            "bf16"
            if args.recipe == "paper"
            and args.device.startswith("cuda")
            and torch.cuda.is_bf16_supported()
            else "fp32"
        )
    if args.seed is not None and args.seed < 0:
        p.error("Use a nonnegative seed")
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world == 1:
        return train(args)
    cuda = args.device.startswith("cuda")
    if cuda:
        args.device = "cuda:" + os.environ["LOCAL_RANK"]
        torch.cuda.set_device(args.device)
    dist.init_process_group(backend="nccl" if cuda else "gloo")
    try:
        train(args, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
