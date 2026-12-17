"""Build the two trained architectures. Each constructor starts with fresh parameters."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

CONFIG = json.loads((Path(__file__).with_name("model.json")).read_text())


def observation_branch():
    from .layers.pyramid import Observation, _adapt_window_blocks
    from .observation import CuboidQueryHead
    from .third_party.da3.dualdpt import DualDPT

    cfg = CONFIG["observation"]
    dpt = DualDPT(
        dim_in=1024,
        patch_size=14,
        features=cfg["fusion_channels"],
        out_channels=cfg["projection_channels"],
        pos_embed=True,
    )
    for name in list(dpt.scratch._modules):
        if name.endswith("_aux") or name == "output_conv2":
            delattr(dpt.scratch, name)
    pyramid = Observation(dpt, cfg, precision="fp32")
    _adapt_window_blocks(pyramid, cfg["bca"])
    for layer in pyramid.modules():
        if isinstance(layer, nn.Dropout):
            layer.p = 0.0
        if (
            isinstance(layer, nn.MultiheadAttention)
            or type(layer).__name__ == "SpatialBoxPrior"
        ):
            layer.dropout = 0.0
    base = SimpleNamespace(observation=pyramid, image_size=518, levels=[0, 1, 2, 3])
    return CuboidQueryHead(
        base, box_conditioning=True, decoder_layers=2, depth_conditioning=True
    )


def motion_branch():
    from .layers.dynamic_pairwise_gmflow import PairwiseDynamicGMFlow
    from .motion import MotionBranch

    opts = CONFIG["motion_options"]
    base = PairwiseDynamicGMFlow(
        {"model": CONFIG, "numerics": CONFIG["numerics"]},
        temporal={"architecture": "pairwise", "state_update": "overwrite"},
        camera_head_activation=opts["camera_head"]["activation"],
        camera_head_input_norm=opts["camera_head"]["input_norm"],
        object_head_activation=opts["object_head"]["activation"],
        object_head_input_norm=opts["object_head"]["input_norm"],
        input_feature_dim=1024,
        pairwise_v2=opts["pairwise_v2"],
        gmflow_matching=opts["gmflow_matching"],
        object_motion=opts["object_motion"],
    )
    with torch.no_grad():
        for head in (base.camera_head, base.object_head):
            head[-1].weight.zero_()
            head[-1].bias.copy_(torch.tensor([1, 0, 0, 0, 1, 0, 0, 0, 0]))
    return MotionBranch(base)


def initialize_pretraining(model, branch, seed):
    """Match the experiment's per-parameter RNG for the observation decoder.

    The feature pyramid and identity-initialized motion model already receive
    the experiment initialization from the seeded constructors.
    """
    if branch != "observation":
        return
    for name, param in model.named_parameters():
        if name.startswith("observation."):
            continue
        key = hashlib.sha256(f"{seed}:{name}".encode()).digest()
        generator = torch.Generator().manual_seed(int.from_bytes(key[:4], "big"))
        if param.ndim > 1:
            nn.init.xavier_uniform_(param, generator=generator)
        elif name.endswith("bias"):
            nn.init.zeros_(param)


def load_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "ema" in state:
        state = state["ema"]
    elif "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)
    return model
