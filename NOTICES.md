# Data and software credits

The [MIT License](LICENSE) covers the original MoCA4D software and the two trained branch weights distributed on [Hugging Face](https://huggingface.co/jeoncwcw/MoCA4D). The files below retain the terms of their respective authors. The MIT license grants no additional rights to third-party weights, images, recordings, third-party software or source datasets.

## Media and data

The light and dark motion films, previews and earlier cut in `assets/demo/` adapt [A Dog Returning a Frisbee by Brixiv on Pexels](https://www.pexels.com/video/a-dog-returning-a-frisbee-7080212/), seconds 9 to 20. The films add predicted cuboids, estimated motion and a virtual scene. See the [Pexels license](https://www.pexels.com/license/). The original MP4 is omitted. The numerical example prompts and calibration in `examples/frisbee-prompts.npz` align with that footage.

`assets/hot3d/` and `assets/carton.jpg` use HOT3D sequence data from Meta Platforms Technologies, LLC. Clip 002241 supplies the seven rectified RGB frames and object annotations for the flask, milk carton and can. The example converts the annotations to camera coordinates and the figure adds projected cuboids. The sequence data and its adapted images are available under CC BY-SA 4.0. [HOT3D](https://facebookresearch.github.io/hot3d/) · [Dataset agreement](https://huggingface.co/datasets/bop-benchmark/hot3d/blob/main/hot3d_dataset_license_agreement.pdf) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

`assets/intersection.jpg` uses Argoverse 2 Sensor frames from log `e42aa296-0e5d-4733-87ec-131a82f917bc`. The figure crops the camera view and overlays method predictions and annotations. © 2018-2022 Argo AI, LLC. The adapted figure is licensed under CC BY-NC-SA 4.0. The numerical Star examples also use an Argoverse 2 recording. [Argoverse 2](https://www.argoverse.org/av2.html) · [Dataset terms](https://argoverse.github.io/user-guide/terms_and_conditions.html) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

## Software

The observation decoder uses the SAM 3 geometry encoder and transformer components from Meta, WildDet3D ray encodings, and the Depth Anything 3 DPT head. The corresponding files and their upstream license notices are in `moca4d/third_party/`. DA3 DPT imports use package-relative paths in this distribution.

| Source | Revision | License supplied with the source |
| --- | --- | --- |
| [SAM 3](https://github.com/facebookresearch/sam3) | `159490bb13108749dd5ceff68f42cd1792e60641` | [SAM License](moca4d/third_party/sam3/LICENSE) |
| [WildDet3D](https://github.com/allenai/WildDet3D) | `1b8aa52b6ff3f00d0ebfa07175efc0c0c440964a` | [Upstream license](moca4d/third_party/wilddet3d/LICENSE) |
| [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) | `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4` | [Apache License 2.0](moca4d/third_party/da3/LICENSE) |

The box-conditioning layers adapt [MoCA3D](https://github.com/jeoncwcw/MoCA3D) by Changwoo Jeon, Rishi Upadhyay and Achuta Kadambi. Its [MIT license and copyright notice](docs/MoCA3D-LICENSE.txt) accompany this distribution.

The packaged SAM 3 geometry encoder creates the coordinate scale directly on the target device. The DA3 DPT modules use local relative imports. See the retained upstream headers and license files. The encoder command fetches the [public DA3-Large-1.1 snapshot](https://huggingface.co/depth-anything/DA3-LARGE-1.1) separately. Optional preparation paths use [SAM 2](https://github.com/facebookresearch/sam2) and [Project Aria Tools](https://github.com/facebookresearch/projectaria_tools).

Consult the source agreements for each [dataset](docs/data.md) before using its data or distributing derived material. The code repository excludes pretrained weights and the original training corpora.
