# Training

The observation and motion branches train separately. The encoder stays frozen. Each optimizer sees one global batch per update. The reference trainer accumulates gradients one object or clip at a time and supports multiple processes through `torchrun`. The final `--output` is an EMA state dictionary ready for inference.

## Check the training loop

After [installing the package](../README.md#run-the-frisbee-example) and [setting up DA3](weights.md), use the small HOT3D validation excerpt only as a software check. You do not need pretrained MoCA4D weights to run these commands.

```bash
moca4d cache --clip assets/hot3d --output runs/hot3d_taps.pt

moca4d train observation --manifest configs/example_training.json --steps 1 \
  --output runs/check-obs.pt
moca4d train motion --manifest configs/example_training.json --steps 1 --horizon 2 \
  --output runs/check-motion.pt --state runs/check-motion-state.pt

moca4d train observation --stage adapt --init runs/check-obs.pt \
  --manifest configs/example_training.json --steps 1 --output runs/check-obs-adapt.pt
moca4d train motion --stage adapt --init runs/check-motion.pt \
  --manifest configs/example_training.json --steps 1 --horizon 2 \
  --output runs/check-motion-adapt.pt
```

The default `local` recipe samples one example and runs one update. It supports short sequences and optional flow. Choose `--steps`, `--batch-size`, `--horizon` and `--max-objects` explicitly for local experiments. Use `--recompute` to trade additional computation for lower motion activation memory.

## Build training manifests

Follow [data preparation](data.md). Each manifest must name its clips. Training reads cached features or encodes the sampled frames on demand. The `paper` recipe requires `split` set to `train` and the dataset names in the table below. The trainer rejects ADT and non-training splits. Keep the held-out source recording IDs outside the training manifests.

| Branch | Pretraining data | Adaptation data |
| --- | --- | --- |
| Observation | `omni3d` | `omni3d`, `hot3d`, `hoi4d`, `av2`, `vkitti2` |
| Motion | `movi-f` | `movi-f`, `hot3d`, `hoi4d`, `av2`, `vkitti2` |

For example, prepare one training directory per dataset with the names below. Motion rows need at least 24 contiguous frames in this recipe. Use `--motion-scenes` for MOVi-F and `--minimum-frames 24` for the other motion rows. The scene layout retains tracks that are visible for only part of a MOVi-F sequence. Generate separate observation rows if shorter sequences are eligible. Include flow for MOVi-F and Virtual KITTI 2 when training motion. Cache one dataset at a time, then combine the manifests. Use an FP32 feature cache for MOVi-F pretraining. FP32 uses about 21.4 MiB per frame and BF16 about 10.7 MiB. For large datasets shard the work and plan storage before encoding.

```bash
for name in omni3d movi-f hot3d hoi4d av2 vkitti2
do
  precision=bf16
  if [ "$name" = "movi-f" ]
  then
    precision=fp32
  fi
  moca4d cache --manifest "clips/$name/manifest.json" --output "runs/$name.json" --precision "$precision"
done

moca4d convert merge runs/omni3d.json runs/hot3d.json runs/hoi4d.json \
  runs/av2.json runs/vkitti2.json --output runs/observation-adapt.json
moca4d convert merge runs/movi-f.json runs/hot3d.json runs/hoi4d.json \
  runs/av2.json runs/vkitti2.json --output runs/motion-adapt.json
```

### Train directly from RGB

If the full cache is too large, use the unmodified conversion manifest and pass `--encoder ckpts/da3` to training. Only the sampled observation frame or motion window is encoded. This uses additional compute and device memory. A manifest can mix cached and uncached rows. The encoder is used for the rows without `features`.

```bash
moca4d train observation --manifest clips/omni3d/manifest.json --encoder ckpts/da3 \
  --steps 1 --output runs/online-obs.pt
moca4d train motion --manifest clips/movi-f/manifest.json --encoder ckpts/da3 \
  --recipe paper --steps 1 --batch-size 1 --output runs/online-motion.pt
```

## Train both branches

These commands select the long schedules. For a short check on production data, add `--steps 1 --batch-size 1`. Use separate paths for pretrained parameters, final EMA weights and restartable training state.

```bash
moca4d train observation --recipe paper --manifest runs/omni3d.json \
  --state runs/obs-pre-state.pt --output runs/obs-pre.pt
moca4d train motion --recipe paper --manifest runs/movi-f.json \
  --state runs/motion-pre-state.pt --output runs/motion-pre.pt

moca4d train observation --recipe paper --stage adapt --init runs/obs-pre.pt \
  --manifest runs/observation-adapt.json --state runs/obs-adapt-state.pt \
  --output runs/obs-adapt.pt
moca4d train motion --recipe paper --stage adapt --init runs/motion-pre.pt \
  --manifest runs/motion-adapt.json --state runs/motion-adapt-state.pt \
  --output runs/motion-adapt.pt
```

Evaluate your EMA weights by passing `--observation runs/obs-adapt.pt --motion runs/motion-adapt.pt` to [inference](inference.md) or [evaluation](evaluation.md). Use the pretraining weights when comparing pretraining-only results.

### Schedules and optimization

The [paper](https://arxiv.org/abs/2611.34370) uses the following budgets. Pretraining visits each eligible object-frame or scene once per epoch. The number of pretraining steps therefore depends on the supplied population.

| Stage | Epochs | Global batch | Reference updates per epoch | Base LR | Head LR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Observation pretrain | 8 | 144 objects | 7,414 | 1e-4 | 1e-4 |
| Motion pretrain | 25 | 32 scenes | 180 | 5e-5 | 5e-5 |
| Observation adapt | 5 | 144 objects | 3,707 | 2e-5 | 5e-5 |
| Motion adapt | 10 | 32 clips | 500 | 3e-5 | 5e-5 |

### Observation branch

The reference population has 1,067,612 object examples. The last global batch contains 140 examples. Each epoch uses a seeded PyTorch permutation. The decoder initializes its parameters with separate name-based seeds. AdamW uses weight decay 1e-4, gradient clipping at 0.1 and EMA decay 0.999. The first 1,000 pretraining updates warm up from 1e-5 to 1e-4. The learning rate stays at 1e-4 through epoch 6 and drops to 1e-5 and 1e-6 in epochs 7 and 8.

Both stages apply the same [augmentation](../moca4d/augmentation.py) to the cached features, prompts and labels. Scale is uniform on [0.75, 1.25] and the probability of horizontal reflection is 0.5. Prompt noise has a standard deviation of 0%, 10% or 20% of the corresponding box dimension with probabilities 0.5, 0.4 and 0.1. The maximum coordinate perturbation is about 10.28 pixels. The [objective](../moca4d/cuboids.py) supervises the final and auxiliary layers. During adaptation each layer selects one of 24 box-equivalent targets jointly for size and orientation.

### Motion branch

The reference population has 5,737 scenes and the last global batch contains nine scenes. A draw represents one scene of 24 frames. AdamW uses weight decay 0.01 and gradient clipping at 1.0. Parameter EMA uses the cumulative mean up to the 0.99 decay cap in pretraining. Adaptation uses 0.99 throughout and reduces both learning rates tenfold at update 4,501 while retaining the optimizer moments.

| Pretraining epochs | 1–5 | 6–10 | 11–15 | 16–20 | 21–25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Probability of using the predicted center | 0 | 0.5 | 0.75 | 0.9 | 1 |

The [schedule](../moca4d/sampling.py) chooses the conditioning mode once per object and scene exposure. A self-conditioned track starts from ground truth on appearance and propagates its predicted center for up to 23 transitions. A teacher-conditioned track uses the previous GT center on every pair. The adaptation probability rises linearly from 0.9 to 1 over 1,250 updates.

The [motion objective](../moca4d/motion_loss.py) supervises both transforms at every visible pair. Within each run, nonoverlapping eight-transition loss windows and a final shorter window start from GT corners. For a fully visible scene the lengths are 8, 8 and 7. These boundaries leave the decoder state and its gradient intact. A gap restarts the state. Windows are weighted by their length, then objects and scenes receive equal weight. The rollout coefficient is 0.1 from the first step. MOVi-F and Virtual KITTI 2 add scene-normalized flow endpoint error with unit weight.

### Adaptation mixture and reproducibility

| Source | HOT3D | HOI4D | AV2 | VKITTI2 | Pretraining source |
| --- | ---: | ---: | ---: | ---: | ---: |
| Observation updates | 3,707 | 2,224 | 3,707 | 1,483 | 7,414 |
| Motion updates | 1,000 | 600 | 1,000 | 400 | 2,000 |

Observation shuffles one 18,535-update budget. Motion shuffles the initial 2,500 updates, then uses the same seeded 500-update extension five times. The default pretraining seed is 42. Adaptation uses 20261104 for the data schedule and retains the original motion policy seed of 42.

The portable trainer accumulates one example at a time. The original jobs used distributed feature queues, batched scene processing and a particular ordering of eligible data. Clip selection, rank-local random draws, feature precision and floating-point reductions can change the resulting weights. The training splits, annotation filters and 2D prompts also affect the comparison. Use the [released EMA files](weights.md) to evaluate the published weights. See [verification](verification.md) for the scope of the numerical checks.

## Resume and distributed training

`--state` saves raw parameters, AdamW moments, EMA, step count and the training configuration. It is written every 500 steps and at completion. Change this interval with `--save-every`. The resumed job checks the manifest and model configuration hashes. Keep the dataset files fixed. `--steps` specifies the total step count, including completed steps. The following command continues the earlier motion check.

```bash
moca4d train motion --manifest configs/example_training.json --horizon 2 \
  --resume runs/check-motion-state.pt --steps 2 --output runs/check-motion-step2.pt
```

Use one process per GPU. Each rank sees a disjoint part of the global batch. The trainer sums gradients across ranks before clipping and writes checkpoints only from rank zero. The paper recipe selects BF16 neural autocast on supported CUDA devices. Geometry, loss reductions and optimizer state use FP32. CPU and the local recipe default to FP32. Override with `--precision`.

```bash
torchrun --standalone --nproc-per-node=4 -m moca4d train motion \
  --recipe paper --stage adapt --manifest runs/motion-adapt.json \
  --init runs/motion-pre.pt --precision bf16 \
  --state runs/distributed-state.pt --output runs/distributed-ema.pt
```
