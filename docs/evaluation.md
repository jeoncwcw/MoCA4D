# Evaluation

`moca4d evaluate` supports three tasks. Keep the same eligible examples, calibration and associated 2D prompts when comparing methods. The optional `--features` argument reuses a DA3 cache. A tracking archive can be scored without loading any neural model.

## The HOT3D check

The bundled excerpt contains raw frames 30–36 of clip 002241. It is useful for regression tests. Its size precludes conclusions about benchmark accuracy.

```bash
moca4d evaluate --clip assets/hot3d \
  --predictions assets/hot3d/paper_predictions.npz \
  --full-history --output runs/archived.json

moca4d infer --clip assets/hot3d --dense --output runs/cold.npz
moca4d evaluate --clip assets/hot3d --predictions runs/cold.npz \
  --output runs/cold.json
```

| Source | Scored frames | Object estimates | Motion pairs |
| --- | --- | ---: | ---: |
| Archived predictions with prior history | 30, 32, 34, 36 | 12 | 9 |
| New track initialized at 30 | 36 | 3 | 0 |

`--full-history` is for archived results that already have valid history at the beginning of the excerpt. The evaluator rejects incompatible score masks. A cold-start export has no motion pair until the fifth observation. Undefined metrics are JSON `null`. Warm-up and intermediate frames in `--dense` exports do not affect the reported scores.

## Tracking

The default is Star with learned camera and object motion. Use `--filter camera-only` for the ablation. `--filter dynamic-kf-size` selects the separate visualization experiment. All methods use the same scoring schedule. The tracker reads only inputs. The evaluator reads labels after prediction for metric computation.

```bash
moca4d evaluate --manifest runs/av2-val.json --subset dynamic \
  --save-predictions runs/av2-star --output runs/av2-star.json
moca4d evaluate --manifest runs/av2-val.json --subset dynamic \
  --filter camera-only --output runs/av2-camera-only.json
```

The [manifest](data.md#choose-the-split-and-track-length) supplies `dataset`, `recording` and `clip`, plus optional `features`. For previously computed results, include `predictions` on every row and keep the exact object ordering. The evaluator checks the frame schedule, timestamps and input fingerprint when present. It rejects duplicate object-time intervals inside a recording.

- **3D IoU** uses the intersection and union of two fully oriented cuboids. The JSON field `iou3d` is a fraction. Multiply it by 100 for the tracking table in the README.
- **CE** (`ce_m`) is Euclidean center distance in meters.
- **CME** (`cme_m_s`) rotates each center error into the common world basis using the ground-truth camera rotation. It measures the change in that error vector divided by elapsed time. A constant world-space offset yields zero CME.
- **RME** (`rme_deg_s`) transports the earlier predicted orientation with the two ground-truth `A @ B` transitions. It aligns equivalent axes by side length, resolves ties by the smallest rotation and divides the remaining geodesic error by seconds.

The default `--subset all` includes every eligible object. `--subset dynamic` selects tracks with at least 0.5 continuous seconds of ground-truth translation at 0.05 m/s or faster, or reliable rotation at 5°/s or faster. Duration is measured between consecutive scored observations in world coordinates, after the six-frame warm-up. The selected identity is the dataset, recording and object UID. Once an object qualifies in any uninterrupted run, all its scored observations in that recording count, including stationary periods. Mark unreliable annotation rotations in `rotation_reliable`. Omission treats rotation as reliable. A visibility gap ends a run and motion pairs never bridge gaps.

For tracking use `datasets.<name>.recording_mean`. The evaluator averages valid events within each object, averages those objects in a recording, then gives recordings equal weight. It includes Star fallbacks and counts them separately. `pooled` gives each available individual value equal weight. A recording without any eligible observations contributes no mean.

## Single-frame lifting

The observation branch alone processes every prompted frame. Supply an Omni3D manifest with eligible labels and the observation checkpoint for the intended stage.

```bash
moca4d evaluate --task observation --manifest runs/omni-val.json \
  --observation runs/obs-pre.pt --output runs/lifting.json
```

`pag_uv_px` is the mean 2D distance after Hungarian matching of projected corners at a 512-pixel reference resolution. It requires positive depths. `pag_depth_pct` uses that same matching to measure relative depth error in percent. `nhd` is the mean 3D Hungarian corner distance divided by the GT box diameter. The report also includes oriented 3D IoU and center error. Use `pooled` to average across individual prompts. Use the corresponding checkpoint for the stage you want to evaluate.

## Rigid motion

The motion-only protocol seeds the cuboid from ground truth. The tracker in the preceding section always starts from its own observation. Use `convert movi-f --motion-scenes` to keep all valid segments for each object. For the paper tables, use the adapted motion checkpoint.

```bash
moca4d evaluate --task motion --manifest runs/movi-val.json --reset 8 \
  --motion ckpts/ema_05000.pt --output runs/reset8.json
moca4d evaluate --task motion --manifest runs/movi-val.json --reset 0 \
  --motion ckpts/ema_05000.pt --output runs/full-rollout.json
```

`--reset 8` reinitializes the cuboid before each block of eight transitions. `--reset 0` initializes once at the start of each uninterrupted run. A destination reused as a GT reset is excluded. The final destination of a run is scored. The 147 reference scenes contain 1,750 objects, 33,859 reset-8 destinations and 37,028 full-rollout destinations. `epe3d_m` averages corresponding corner distances. `mte_m` first takes a temporal median per corner over all scored runs of an object and then averages corners. `object_re_deg` measures the geodesic error of the predicted inter-frame object rotation. IoU uses the propagated and true boxes in the destination camera.

Review the [metric code](../moca4d/metrics.py) and [aggregation](../moca4d/evaluation.py) before comparing populations. The paper tables use fixed benchmark populations. The adapters do not include private selection files or third-party baseline outputs.
