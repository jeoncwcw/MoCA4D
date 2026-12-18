<h1 align="center">
  MoCA4D: Monocular 3D Bounding Box Lifting<br>and Tracking with Camera and Object Motion<br>
  <sub><sup>Changwoo Jeon &nbsp;·&nbsp; Jongyoo Kim &emsp;|&emsp; Yonsei University</sup></sub>
</h1>

<p align="center">
  <a href="https://jeoncwcw.github.io/moca4d/">🌐&nbsp;Project</a> &ensp;
  <a href="https://arxiv.org/abs/2611.34370">📄&nbsp;arXiv</a> &ensp;
  <a href="https://arxiv.org/pdf/2611.34370">📑&nbsp;PDF</a> &ensp;
  <a href="https://huggingface.co/jeoncwcw/MoCA4D">🤗&nbsp;Hugging&nbsp;Face</a> &ensp;
  <a href="#environment-setup">⚙️&nbsp;Setup</a> &ensp;
  <a href="#run-the-frisbee-example">🐾&nbsp;Demo</a> &ensp;
  <a href="docs/data.md">🗂️&nbsp;Data</a> &ensp;
  <a href="docs/training.md">🛠️&nbsp;Training</a> &ensp;
  <a href="docs/evaluation.md">📊&nbsp;Evaluation</a>
</p>

<details name="moca4d-film" open>
<summary><strong>🎬&nbsp; 18-second demo</strong> &nbsp;·&nbsp; Auto theme</summary>

<p align="center">
  <a href="https://jeoncwcw.github.io/moca4d/#demo">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="assets/demo/motion/dark.jpg">
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/demo/motion/light.jpg">
    <source media="(prefers-color-scheme: dark)" type="image/webp" srcset="assets/demo/motion/preview-dark.webp">
    <source media="(prefers-color-scheme: dark)" srcset="assets/demo/motion/dark.jpg">
    <source media="(prefers-color-scheme: light)" type="image/webp" srcset="assets/demo/motion/preview-light.webp">
    <img width="800" src="assets/demo/motion/light.jpg" alt="A dog runs with a frisbee. The view pulls back to show camera and object motion, then reveals the predicted and updated 3D boxes.">
  </picture>
  </a>
</p>
</details>

<details name="moca4d-film">
<summary>☀️&nbsp; Light &nbsp;·&nbsp; Video controls</summary>

https://github.com/user-attachments/assets/96b2decd-486d-4019-b3c9-ddb1779c86d4

</details>

<details name="moca4d-film">
<summary>🌙&nbsp; Dark &nbsp;·&nbsp; Video controls</summary>

https://github.com/user-attachments/assets/84d8c1da-b52d-4d2e-a797-909ac9b22140

</details>

MoCA4D lifts **2D tracks into metric 3D boxes** in monocular video. Given RGB frames, camera intrinsics and a 2D box per object per frame, it estimates the camera motion shared by all objects, each object's motion and the eight corners of each box in the current camera frame.

In the [demo](assets/demo/motion/README.md), **orange** follows the camera and **teal** follows the dog. The dashed box shows the prediction from motion. The solid box incorporates the new observation. The camera model and the textured dog illustrate the estimates. The footage has no 3D ground truth. [Compare Star and Dynamic KF + size on eight videos](https://jeoncwcw.github.io/moca4d/#tracks).

## Environment setup

Use **Python 3.11**. For video preparation and MP4 export, install **FFmpeg** with the `libx264` encoder on your `PATH`. The [offline HOT3D replay](#verify-the-installation-on-hot3d) needs only NumPy and Pillow. You can skip the rest of setup for that check.

| Hardware | How to run inference |
| --- | --- |
| CPU | Use `--device cpu`. The full frisbee example runs without a dedicated GPU. |
| Apple silicon | Add `--device mps` to `moca4d infer` to use the GPU. macOS defaults to CPU. |
| NVIDIA GPU | Inference selects CUDA automatically when available. Use `--device cuda:0` to select a device. |

We tested CPU and MPS inference on an **Apple M3 with 16 GB of unified memory**. CPU inference peaked at **3.3 GiB** of resident memory for the 165-frame frisbee clip and **5.2 GiB** for the seven-frame HOT3D check. These measurements cover the example runs only. Minimum RAM, CUDA VRAM and training requirements vary by workload. [Test details](docs/verification.md#hardware-checks) · [Training guide](docs/training.md)

### Install

```bash
git clone https://github.com/jeoncwcw/MoCA4D.git
cd MoCA4D
python3.11 -m venv .venv
source .venv/bin/activate
```

For CUDA, install [PyTorch and torchvision](https://pytorch.org/get-started/locally/) for your system in the activated environment first. Then run these commands from the repository root.

```bash
python -m pip install -e '.[video]'
ffmpeg -hide_banner -encoders | grep libx264
```

### Download weights

The [two trained branches](https://huggingface.co/jeoncwcw/MoCA4D) and the frozen DA3-Large-1.1 encoder take **1.90 GiB** together under `ckpts/`. Both commands verify SHA-256 digests. [File layout and checksums](docs/weights.md)

```bash
moca4d weights fetch
moca4d weights encoder
```

## Run the frisbee example

Get the **3840 × 2160, 24 fps** version of [A Dog Returning a Frisbee by Brixiv](https://www.pexels.com/video/a-dog-returning-a-frisbee-7080212/) from Pexels. Save it as `frisbee.mp4`. The preparation script selects seconds 9–20 and aligns the included prompts and estimated intrinsics with 165 frames at 15 Hz.

```bash
python examples/frisbee.py frisbee.mp4
moca4d infer --clip runs/frisbee --filter dynamic-kf-size --dense \
  --output runs/frisbee-kf.npz
moca4d render --clip runs/frisbee --predictions runs/frisbee-kf.npz \
  --prior --output runs/frisbee-kf.mp4
```

This produces an 11-second overlay on the original viewpoint. The film above adds a virtual viewpoint, pauses and a 24 fps presentation. **Dynamic KF + size** is an experimental demo option. It smooths the center, orientation and apparent size.

**Star is the default and the method evaluated in the paper.** Omit `--filter` to use it. Add `--dense` for video playback. Without `--dense`, tracking outputs only complete four-observation estimates.

```bash
moca4d infer --clip runs/frisbee --dense --output runs/frisbee-star.npz
moca4d render --clip runs/frisbee --predictions runs/frisbee-star.npz \
  --output runs/frisbee-star.mp4
```

[Reuse features for both filters](docs/inference.md#one-encoder-pass-two-filters) · [Track your own video](docs/inference.md#your-own-video) · [Output arrays](docs/inference.md#output-arrays)

## How it works

1. **Lift a prompt.** A frozen DA3 encoder processes each frame once. The [observation branch](moca4d/observation.py) uses four feature levels, a 2D box and camera intrinsics to estimate center, size and orientation every other frame.
2. **Propagate the box.** The [motion branch](moca4d/motion.py) compares consecutive frames. It predicts a shared camera transform `A` and an object transform `B` conditioned on the object's last 3D center. The product `A @ B` moves the box into the current camera frame.
3. **Refine the estimate.** [Star](moca4d/star.py) transports three past estimates to the present, refines depth along the current viewing ray and combines orientations after resolving equivalent box axes. It keeps the observed dimensions. The corrected box becomes part of the next history.

## Verify the installation on HOT3D

For a quick CPU check, install just NumPy and Pillow. Replay the four archived observations and verify five Star updates against stored reference values.

```bash
python -m pip install 'numpy>=1.26,<2' 'Pillow>=10'
python demo.py --output runs/carton.png
```

![Three objects in HOT3D, including a milk carton turning in a hand. The rows compare ground truth and four tracking methods.](assets/carton.jpg)

To run the trained models on the seven bundled RGB frames, use the full install and checkpoints above.

```bash
moca4d infer --clip assets/hot3d --output runs/hot3d.npz
moca4d evaluate --clip assets/hot3d --predictions runs/hot3d.npz \
  --output runs/hot3d.json
```

Starting from an empty history gives three boxes at frame 36. The replay includes earlier predictions from the longer recording. [Why the output counts differ](docs/evaluation.md#the-hot3d-check)

## Training and evaluation

| Goal | Guide |
| --- | --- |
| Prepare a recording, a TFRecord shard or a dataset split | [Data conversion and clip format](docs/data.md) |
| Train either branch, adapt to real data or resume a run | [Training recipes](docs/training.md) |
| Score lifting, rigid motion or tracking | [Evaluation protocols](docs/evaluation.md) |
| Check the code and installed dependencies | [Local verification](docs/verification.md) |

### Dynamic-object tracking

The [paper](https://arxiv.org/abs/2611.34370) reports the following results for **Star with camera and object motion**. Tracks start from predicted boxes and run without ground-truth resets.

| Dataset | Objects | 3D IoU ↑ (%) | Center error ↓ (m) | Center-motion error ↓ (m/s) | Rotation-motion error ↓ (°/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Argoverse 2 | 2,692 | 19.528 | 6.381 | 4.826 | 12.788 |
| Aria Digital Twin | 109 | 2.784 | 0.612 | 0.449 | 67.531 |

The motion metrics measure how well changes in the estimated box follow the object. Absolute localization remains difficult, particularly for small objects. [Multi-vehicle example](assets/intersection.jpg)

## Citation

```bibtex
@article{jeon2026moca4d,
  title   = {{MoCA4D}: Monocular 3D Bounding Box Lifting and Tracking with Camera and Object Motion},
  author  = {Jeon, Changwoo and Kim, Jongyoo},
  journal = {arXiv preprint arXiv:2611.34370},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.34370}
}
```

## Credits and licensing

The original MoCA4D code and [two EMA checkpoints](https://huggingface.co/jeoncwcw/MoCA4D) are released under the [MIT License](LICENSE). Third-party software, datasets, media and the DA3 encoder retain their own terms. See [credits and notices](NOTICES.md) for MoCA3D, Depth Anything 3, SAM 3, WildDet3D, HOT3D, Argoverse 2 and the Pexels footage.
