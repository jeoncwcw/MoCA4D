# Inference

The [frisbee walkthrough](../README.md#run-the-frisbee-example) starts from a local copy of the Pexels clip and uses [stored prompts](../examples/frisbee-prompts.npz). They contain a single dog track, an approximate intrinsic matrix and nanosecond timestamps. The matrix uses median focal estimates from five frames and a centered principal point. The cinematography, grid and textured surface in the film are presentation elements. The executable example outputs numerical estimates and a projected box video.

If the original file has been re-encoded, `python examples/frisbee.py frisbee.mp4 --allow-reencode` skips the original-file digest check. Use it only for the same, uncut 24 fps footage. Verify the prompts against the images after seeking. A temporal offset changes the task.

## One encoder pass, two filters

For comparisons, cache the frozen features once. FP32 preserves the precision of direct inference. The 165-frame cache needs about 3.45 GiB and roughly twice that while writing. The default BF16 cache uses half as much space and can change predictions slightly.

```bash
moca4d cache --clip runs/frisbee --precision fp32 --output runs/frisbee.pt
moca4d infer --clip runs/frisbee --features runs/frisbee.pt \
  --dense --output runs/star.npz
moca4d infer --clip runs/frisbee --features runs/frisbee.pt \
  --filter dynamic-kf-size --dense --output runs/kf.npz
moca4d render --clip runs/frisbee --predictions runs/kf.npz \
  --prior --output runs/kf.mp4
```

A cache is bound to the input archive and the exact RGB files. Changes to the boxes, timestamps, calibration or pixels require a fresh cache. To save space, leave off `--features` and read RGB directly. Inference selects CUDA when available and CPU otherwise. Pass `--device cpu`, `--device cuda:0` or, on Apple silicon, `--device mps` to `moca4d infer` to select a device explicitly. See [hardware checks](verification.md#hardware-checks).

## Your own video

Use a rectified pinhole video or a directory of zero-padded, lexicographically sorted PNG/JPEG files. Supply a JSON or NPZ file in the **source image coordinates**. The following JSON illustrates one object over two 1280 × 720 frames.

```json
{
  "object_id": [7],
  "fps": 15,
  "K": [[1080, 0, 640], [0, 1080, 360], [0, 0, 1]],
  "boxes": [[[420, 180, 670, 440], [428, 178, 678, 439]]]
}
```

`boxes` has shape `[N,T,4]`, in pixel-edge `[left,top,right,bottom]` order. `K` may be a single matrix or `[T,3,3]`. For varying frame times supply integer `timestamp_ns[T]` instead of `fps`. Give every tracked object a stable integer ID and a prompt for every frame. Split the clip at missing observations or discontinuities. MoCA4D takes associations as input. It does not detect or re-identify objects.

```bash
moca4d prepare media video.mp4 --prompts prompts.json --keep-source \
  --output clips/my-video
moca4d infer --clip clips/my-video --dense --output runs/my-video.npz
moca4d render --clip clips/my-video --predictions runs/my-video.npz \
  --output runs/my-video.mp4
```

The converter letterboxes the frames to 518 × 518 and applies the same transform to prompts and intrinsics. `--keep-source` retains the unpadded images for rendering. It stores no absolute file paths. Without that option the overlay uses the model canvas. Use `.png` or `.jpg` as the output extension to save up to four frames as a contact sheet. Video export is silent H.264 at a constant mean sample rate. The numerical outputs keep the original timestamps.

## Temporal behavior

| Mode | Update |
| --- | --- |
| `star` | Default. Refine depth and rotation using the current observation and three propagated states. Keep the current dimensions. |
| `camera-only` | Star ablation with identity object motion. |
| `dynamic-kf-size` | Experimental demo filter. Propagate with the learned motion and update bearing, log depth, orientation and apparent extents. Its noise settings are tuned for the example's 15 Hz sampling. |

Every method gets a fresh cuboid on local indices 0, 2, 4, … and uses both images of each adjacent pair for motion. A dashed box drawn by `--prior` shows the learned transform before correction on an observation frame. It is a current-frame estimate. At index 6, the first four observations are available. The default export keeps indices 6, 8, 10, … for all methods. Use `--dense` to see the warm-up and every intervening propagation, including on clips shorter than seven frames.

## Output arrays

Load results using `np.load(path, allow_pickle=False)`. Let `T` be input frames, `N` objects, `S` selected output frames and `U` the number of observations. Coordinates use meters and OpenCV axes, with x right, y down and z forward. Transforms act on column vectors.

| Field | Shape | Interpretation |
| --- | --- | --- |
| `frame`, `timestamp_ns` | `[S]` | Selected original frame IDs and times |
| `object_id` | `[N]` | Stable track IDs |
| `corners` | `[N,S,8,3]` | Output cuboids in current camera coordinates |
| `score_mask` | `[S]` | Complete-history evaluation events |
| `fallback` | `[N,S]` | Star used the current observation after an invalid fusion |
| `center`, `rotation`, `size` | `[N,S,3]`, `[N,S,3,3]`, `[N,S,3]` | Cuboid parameters retained at prediction precision for axis alignment |
| `observation_frame`, `observations` | `[U]`, `[N,U,8,3]` | Uncorrected even-index observations |
| `raw_frame` | `[T]` | Input frame IDs for the transforms below |
| `A` | `[T-1,4,4]` | Camera-coordinate change from raw index `i` to `i+1` |
| `B` | `[N,T-1,4,4]` | Object motion in the earlier camera frame, for the newest propagated state |
| `world_from_camera` | `[T,4,4]` | Accumulated camera pose relative to the first camera |
| `method`, `clip_key` | scalars | Filter name and input fingerprint |

Star computes a separate `B` for each surviving history center. The exported `B` describes the most recent one. To obtain world coordinates, map selected frame IDs to the full camera timeline first.

```python
import numpy as np

with np.load("runs/frisbee-star.npz", allow_pickle=False) as d:
    i = np.searchsorted(d["raw_frame"], d["frame"])
    C = d["world_from_camera"][i]
    world = d["corners"] @ C[:, :3, :3].transpose(0, 2, 1) + C[:, None, :3, 3]
    centers = world.mean(axis=2)
```

The camera trajectory is estimated and can drift. Errors in the input prompts and focal length can change the apparent scale and depth. The rigid box approximates deformable objects such as a running dog.
