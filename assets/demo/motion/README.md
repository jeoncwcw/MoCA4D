# MoCA4D · Motion prediction and box update

[Light MP4](light.mp4) · [Dark MP4](dark.mp4) · 1280 × 720 · 24 fps · 18 seconds · Silent

Watch the [interactive demo](https://jeoncwcw.github.io/moca4d/#demo) or open the [local player](index.html). **Auto** follows the device theme, including changes during playback. **Light** and **Dark** temporarily override it. Pause to inspect a frame, press **Stop** to return to the start or choose a chapter to inspect the same instant in either version.

| Time | What to look for |
| --- | --- |
| 00.00 s | The input video and the first projected box |
| 04.67 s | The camera path in orange and the object path in teal |
| 06.04 s | The dashed box from the dynamics branch |
| 06.88 s | The solid 3D box after the observation update |
| 10.33 s | The original viewpoint and projected box on the camera display |
| 13.46 s | Another update from a different viewing angle |

## What the model estimates

The dynamics branch uses the last corrected 3D center. The dashed cuboid applies the learned camera and object transforms `A_t @ B_t` to the previous corrected box. It uses the current pair of frames, before the new box observation and filter residual. The solid cuboid is the **Dynamic KF + size** estimate after the update. This experimental demo variant adjusts center, orientation and apparent size. No ground-truth poses or boxes are available for this footage.

The tracker runs at 15 Hz. After initialization, new cuboid observations arrive every other step. We interpolate to 24 fps for display. The film holds three input frames to show the change of viewpoint and the two updates. The dashed cuboids use measured steps 56 and 128, indexed from zero.

The grid provides a visual reference. The two paths trace past positions projected onto the ground plane. The enlarged camera body, light rays and screen are presentation elements. We texture the visible surface of the dog using the input footage, a SAM 2.1 mask and DA3 monocular depth. MoCA4D estimates the motion and boxes.

## Embed the player

To use this demo on a static website, keep this folder together. The following example assumes the page is at the site root. Remove `?embed` to include the chapter buttons and theme controls.

```html
<iframe src="assets/demo/motion/index.html?embed"
        title="MoCA4D camera and object motion demo"
        style="width:100%;aspect-ratio:16/9;border:0;display:block"
        loading="lazy" allowfullscreen></iframe>
```

The repository preview plays the full 18-second sequence once at 24 fps. It follows the display theme and uses a still image when reduced motion is enabled. Expand **Light** or **Dark** in the [repository README](../../../README.md) for playback controls. The MP4 links above provide both original 720p videos.

## Credits

Video adapted from [A Dog Returning a Frisbee by Brixiv on Pexels](https://www.pexels.com/video/a-dog-returning-a-frisbee-7080212/), 00:09 to 00:20. See the [Pexels license](https://www.pexels.com/license/).

[Earlier 14-second cut](../README.md)
