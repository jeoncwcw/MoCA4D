# Data preparation

Use [the media guide](inference.md#your-own-video) for your own rectified video. This page covers labeled data. Obtain the original datasets under their respective terms. The converters read local files. They do not download datasets or assign benchmark splits.

## Choose the split and track length

Convert one source unit at a time. Every command writes a **new directory** containing `manifest.json` and `clips/`. Use `--split train`, `val` or `test` according to the source split. Keep recordings, scenes and participant identities disjoint where required by the protocol. The ADT adapter rejects training splits.

The converters break a track at a missing pose, invalid prompt or time gap. Objects with the same continuous visibility interval share a clip. `--minimum-frames` controls which segments survive. Choose 1 for observation data, 7 for tracking and 24 for the full-length motion recipe. A motion training example samples a contiguous window inside one clip.

For repeated conversions, assign distinct output directories. Combine the resulting manifests without copying images.

```bash
moca4d convert merge clips/hot-a/manifest.json clips/hot-b/manifest.json \
  --output clips/hot-train.json
moca4d cache --manifest clips/hot-train.json --output runs/hot-train.json
```

A manifest is a JSON list. Paths are relative to the file. The cache command adds `features`. A tracking evaluation manifest can also specify `predictions` on every row. For tracking, preserve stable recording and object identities across clips. HOT3D uses its sequence ID by default. The common recording reader honors `metadata.json` grouping and object UIDs when available. Supply `--recording` to override the recording group. With separate units, retain the original timestamps so the same object has disjoint intervals.

```json
[
  {
    "clip": "clips/00000000",
    "dataset": "hot3d",
    "recording": "sequence-01",
    "split": "train",
    "objects": 2,
    "frames": 32
  }
]
```

## Observation pretraining

[Omni3D](https://github.com/facebookresearch/omni3d) annotations are grouped by image. The reader uses `file_path`, `K`, `width` and `height` from the image record. Supply camera-frame `center_cam`, `dimensions` in width/height/length order, `R_cam`, `bbox3D_cam` and pixel-edge `bbox2D_tight` on each annotation.

```bash
moca4d convert omni3d data/Omni3D/train.json --image-root data \
  --ids data/Omni3D/eligible-train-ids.json --split train --output clips/omni-train
```

Use a JSON array of eligible integer annotation IDs from the desired category and difficulty protocol or supply a prefiltered annotation file and omit `--ids`. The basic converter checks geometry and ignore flags. It does not recreate the 50-class population from an arbitrary raw JSON file. Missing tight boxes are counted and skipped. To derive them from projected cuboids, install [SAM 2](https://github.com/facebookresearch/sam2) separately and add `--sam-weights PATH_TO_SAM2_1_HIERA_LARGE`. Keep the source of 2D prompts consistent when comparing results.

## Motion pretraining

Use an uncompressed [MOVi-F](https://github.com/google-research/kubric) TFRecord shard with 24-frame scenes. The reader checks the record CRCs, converts the camera axes and verifies that the ground-truth transforms recover the next ordered cuboid. The flow target uses a 37 × 37 grid, a forward/backward consistency check and instance boundaries. Flow is enabled by default. Use `--no-flow` only when that supervision is unnecessary.

```bash
moca4d convert movi-f data/movi-f/train.tfrecord-00000-of-00001 \
  --split train --motion-scenes --output clips/movi-f
```

`--start` and `--limit` select records within a shard. The source frame rate is used when available. `--fps` supplies the fallback, which defaults to 12. Keep every scene in a single split.

`--motion-scenes` writes one row per scene. The `pair_valid` array has shape `[N,T-1]`. Only marked transitions can reach the motion decoder. A missing detection terminates the run, and the next run uses a fresh seed. The full scene shares one flow field. Use this layout for `train motion --recipe paper` and `evaluate --task motion`. For per-run tracking or local training, omit `--motion-scenes` and choose the desired minimum length.

## Real and driving sequences

Use the optional extras where needed. The Aria adapter uses Project Aria Tools and the road readers use pandas and PyArrow.

```bash
python -m pip install -e '.[video,aria,road]'
```

### HOT3D and Aria Digital Twin

For [HOT3D](https://facebookresearch.github.io/hot3d/) use an Aria clip tar and its model metadata. For [ADT](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_digital_twin_dataset/dataset_download) use a directory containing `video.vrs`, `metadata.json`, `instances.json`, `aria_trajectory.csv`, `scene_objects.csv`, `3d_bounding_box.csv` and `2d_bounding_box.csv`.

```bash
moca4d convert hot3d data/HOT3D/clip.tar --models-info data/HOT3D/models_info.json \
  --split train --minimum-frames 24 --output clips/hot-train
moca4d convert adt data/ADT/sequence --split val --minimum-frames 7 \
  --output clips/adt-val
```

These adapters use RGB stream `214-1`, rectify fisheye images to an upright pinhole view, transform camera poses to the new basis and retain a valid-pixel mask. HOT3D model bounds must be in meters. Use `--model-scale 0.001` if the input file is in millimeters. `--start` and `--limit` select frames. The source adapter uses contiguous indices for object IDs in a conversion. Convert each recording in one pass to keep this indexing consistent.

### HOI4D

Use an extracted [HOI4D](https://hoi4d.github.io/) sequence with a single rigid object. The RGB root contains `align_rgb/image.mp4` at 15 Hz. The annotation root contains `3Dseg/output.log`, `objpose/*.json` and `2Dseg/mask/*.png` or `2Dseg/shift_mask/*.png`. This reader uses the first object mask color and checks the object ID and rigid dimensions.

```bash
moca4d convert hoi4d data/HOI4D/sequence --labels data/HOI4D_annotations/sequence \
  --intrinsics data/camera_params/camera/intrin.npy --recording participant-seq01 \
  --split train --minimum-frames 24 --output clips/hoi-train
```

### Argoverse 2

Use an [AV2 Sensor](https://www.argoverse.org/av2.html) log with calibration, ego poses, 3D annotations and `sensors/cameras/ring_front_center/*.jpg`. The paper uses SAM 2.1 pseudo boxes. The reader aligns annotated timestamps to the nearest camera capture within 25 ms, interpolates ego and object poses and selects rigid categories.

```bash
moca4d convert av2 data/av2/log --prompts data/av2/log-prompts.npz \
  --split val --minimum-frames 7 --output clips/av2-val
```

The prompt NPZ supplies `track_uuid[N]` as Unicode strings, `timestamp_ns[T]` as aligned camera timestamps and `boxes[N,T,4]` as native-image pixel xyxy. Mark missing prompts with NaN. The converter checks UUIDs and timestamps. To generate masks from projected cuboids, replace `--prompts ...` with `--sam-weights PATH_TO_SAM2_1_HIERA_SMALL` and install SAM 2 separately. The AV2 option checks the mask confidence and containment in its projected prompt. This preprocessing uses annotated geometry. A deployed tracker needs independently supplied 2D tracks.

### Virtual KITTI 2

Extract [Virtual KITTI 2](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/) modalities into the same scene/variation directory. The reader expects `pose.txt`, `bbox.txt`, `intrinsic.txt`, `extrinsic.txt`, `frames/rgb/Camera_0/rgb_*.jpg` and `frames/forwardFlow/Camera_0/flow_*.png`. It uses the 10 Hz index time base and verifies camera and world positions. Choose `--camera 1` for the other view.

```bash
moca4d convert vkitti2 data/VKITTI2/Scene01/clone --camera 0 \
  --split train --minimum-frames 24 --output clips/vkitti-train
```

## Already prepared recordings

For an existing recording with `rgb.tar` and `annotations.npz`, extract one jointly visible interval or enumerate all uninterrupted tracks. Index arguments refer to rows of the recording arrays. The archive contains six-digit JPEG names such as `000030.jpg`.

```bash
moca4d prepare recording data/recording clips/one --objects 0 1 4 --start 30 --length 7
moca4d convert recording data/recording --name hot3d --split val \
  --minimum-frames 7 --output clips/all
```

See [the extraction code](../moca4d/prepare.py) for the required recording arrays. A target export contains the following files.

| File | Contents |
| --- | --- |
| `rgb/030.jpg` or `rgb/030.png` | Rectified RGB, named by integer frame ID, padded to at least three digits |
| `inputs.npz` | `frame[T]`, `timestamp_ns[T]`, `object_id[N]`, `K[T,3,3]`, normalized xyxy `boxes[N,T,4]` and Boolean `valid_mask[T,518,518]` |
| `targets.npz` | Observation fields `gt_center[N,T,3]`, `gt_dims[N,T,3]` in width/height/length order, `gt_rotation[N,T,3,3]`, `gt_corners[N,T,8,3]` |
| `targets.npz` for motion | Also `A[T-1,4,4]`, `B[N,T-1,4,4]` and time-consistent `corners[N,T,8,3]`. Optional Boolean `rotation_reliable[N]` or `[N,T-1]` controls dynamic selection. |
| `flow.npz` | Optional normalized forward displacement `flow[T-1,1369,2]` and Boolean `valid[T-1,1369]` |

For custom labeled videos, add `corners` and `world_from_camera[T,4,4]` to the [media prompts](inference.md#your-own-video). `moca4d prepare media` derives both sets of targets. Use right-handed corners in binary XYZ order from `000` to `111`, with edges 0→4, 0→2 and 0→1 along local X, Y and Z. Use a stable corner identity over time. Each object has fixed local dimensions. The observation head can permute equivalent box axes. The temporal labels retain physical correspondence.

The source conventions, split definitions, prompt provenance, accepted IDs and gap policy all affect the final population. Keep those records with your experiment. The repository includes only a small verification excerpt.
