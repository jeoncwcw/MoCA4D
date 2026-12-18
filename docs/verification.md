# Verification

The quick replay uses NumPy and Pillow and runs with no network access. The rest of these checks assume an editable installation of the repository.

## Run the checks

```bash
python -m pip install -e '.[video,dev]'
python -m pytest -q
ruff check .
ruff format --check .
```

Install `.[video,dev,aria,road]` to include the optional Aria and driving-data tests. Without those dependencies the corresponding tests are skipped. The test suite does not fetch model weights, source videos or datasets.

For a numerical check with [the pretrained branches and DA3](weights.md), run

```bash
python tools/check_install.py
python tools/check_install.py --training
```

The second command includes the first check and one pretraining and one adaptation update per branch. It writes temporary files, checks the expected number of estimates, verifies camera composition, then removes the test outputs. It leaves `ckpts/` untouched. Use `--root PATH` to supply an alternate checkpoint directory.

## Hardware checks

We tested [the setup and examples](../README.md#environment-setup) on an Apple M3 with 16 GB of unified memory, macOS, Python 3.11, PyTorch 2.15.0, torchvision 0.29.2, NumPy 1.26.4 and OpenCV 4.11. A separate environment with just NumPy and Pillow passed all five replay checks.

| Command | Input | Devices tested | Peak CPU process RSS |
| --- | --- | --- | ---: |
| `python demo.py` | Four archived HOT3D frames | CPU | 63 MiB |
| `moca4d infer` with Star | Seven HOT3D frames, three tracks | CPU, MPS | 5.2 GiB |
| `moca4d infer --filter dynamic-kf-size --dense` | 165 frisbee frames, one track | CPU, MPS | 3.3 GiB |

For each inference run we read RGB frames directly and used the released checkpoints. Both devices produced the same output counts and masks. The largest difference in estimated 3D centers between CPU and MPS was below 0.03 mm on these clips. This compares two executions of the model. It does not measure tracking accuracy.

To measure peak resident memory on macOS, prefix the command with `/usr/bin/time -l` and read `maximum resident set size` in bytes. The table reports the CPU process for each separate run, excluding other applications, video preparation and rendering. Memory use depends on the workload and system. We have not established a minimum system RAM or GPU VRAM requirement. For training and [feature caching](inference.md#one-encoder-pass-two-filters), budget separately for the dataset and stored features.

## Scope of the release checks

| Path | Coverage |
| --- | --- |
| CPU replay | Four HOT3D prediction frames and five numerical Star reference cases |
| Fresh model inference | Three HOT3D tracks, direct RGB and FP32 cache, both real-data EMA state dictionaries and the pinned DA3 backbone |
| Dog example | 165 frames at 15 Hz, Star and Dynamic KF + size, projected overlay export |
| Training | Both branches and both stages on the short excerpt. Compared resumed updates with uninterrupted runs for both branches and compared a two-process CPU update with single-process accumulation. |
| Data | HOT3D label round trip, synthetic file-format fixtures, Aria calibration and CSV alignment with a mock VRS provider, flow-grid checks and corrupted-record rejection |
| Evaluation | Convex 3D intersection, camera-compensated motion, axis symmetry, dynamic selection, temporal coverage and recording-level averaging |

On the tested CPU build, cold-start Star on the bundled clip produced a mean 3D IoU of approximately 0.579 and center error of 0.0186 m across three objects at frame 36. The archived longer-history excerpt gave approximately 0.550 and 0.0186 m across twelve estimates. These values are small regression checks. Precision, encoder build and device can affect them.

## Comparison with the paper implementation

The following checks separate fresh forward passes and training tests from evaluation on saved predictions. The checks used the released EMA files. The original experiment logs and benchmark predictions are outside this repository.

| Check | Result |
| --- | --- |
| Forward pass on the seven HOT3D frames | 28 encoder feature maps and 61 arrays, including raw observations, camera and object transforms, centers and final corners, matched the submission code exactly on CPU in FP32. |
| Recursive Star | 24 synthetic sequences of 48 frames exercised 504 full-history events. The largest absolute corner difference was below 3 × 10⁻¹⁵ m. All fallback decisions matched. |
| Training components | The initial state dictionaries matched for all 476 observation and 249 motion entries. Augmentation, objectives and their gradients matched on 72 observation draws and 12 motion batches, including visibility gaps. |
| Adaptation schedule | The dataset order matched all 18,535 recorded observation steps and all 3,929 available motion steps. The remaining 1,071 motion steps follow the continuation schedule. |
| Tracking evaluation | Rescoring 634,023 archived estimates across 1,015 units selected the same 3,393 dynamic objects. The four recording-mean metrics on each of AV2, ADT, HOT3D and HOI4D agreed within 10⁻¹⁰ in native units. |
| Omni3D evaluation | Rescoring 177,561 archived predictions yielded 19.2080% overall 3D IoU. The aggregate difference was below 10⁻¹⁰ percentage points. |
| MOVi-F evaluation | The selected frames matched 37,028 full-rollout and 33,859 reset-8 scores across 147 scenes. Reaggregating the saved scores reproduced 56.8347% and 71.7159% 3D IoU, respectively. |

We compared the paper implementation on CPU. The full training runs, fresh inference on every benchmark frame, SAM 2 prompt generation at dataset scale, GPU mixed precision and multi-GPU training were outside these checks. See the [training notes](training.md#adaptation-mixture-and-reproducibility) for differences in data loading and execution.
