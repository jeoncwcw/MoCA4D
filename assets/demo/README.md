# MoCA4D · Camera and object motion

[![A dog carrying a frisbee, its predicted 3D box and the moving camera](moca4d-frisbee.jpg)](moca4d-frisbee.mp4)

[Watch the 14-second film](moca4d-frisbee.mp4) · 1280 × 720 · 24 fps · Silent

The view pulls back from a single video to show the estimated camera trajectory in orange and the dog's trajectory in teal. The wireframe shows the predicted 3D cuboid. Two short pauses let the viewer see the same frame from a different angle.

This example uses **Dynamic KF + size**, an experimental alternative to Star fusion. The dynamics branch predicts motion from the previous corrected 3D center. A causal Kalman filter updates position, orientation and apparent size from the observation branch. The tracker runs at 15 Hz with a new cuboid observation every second frame. The film interpolates the estimates for 24 fps playback.

The dog uses the visible surface of the original footage with a segmentation mask and monocular depth. The grid is a visual reference, and the camera model is enlarged for clarity. Neither the visible surface nor the camera body is a 3D reconstruction produced by MoCA4D.

Footage adapted from [A Dog Returning a Frisbee by Brixiv on Pexels](https://www.pexels.com/video/a-dog-returning-a-frisbee-7080212/), 00:09–00:20. The original footage is covered by the [Pexels license](https://www.pexels.com/license/).
