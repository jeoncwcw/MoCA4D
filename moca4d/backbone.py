"""One frozen, single-view DA3 pass supplies both branches."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


def load_encoder(checkpoint, device):
    from .weights import use_da3_source

    root = Path(checkpoint)
    DinoV2 = use_da3_source(root)
    cfg = json.loads((root / "config.json").read_text())
    if cfg["model_name"] != "da3-large":
        raise ValueError("Expected DA3-LARGE-1.1")
    args = dict(cfg["config"]["net"])
    args.pop("__object__", None)
    model = DinoV2(**args)
    if list(model.out_layers) != [11, 15, 19, 23] or not model.cat_token:
        raise ValueError("Unexpected DA3 feature taps")
    prefix = "model.backbone."
    with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as weights:
        state = {
            k[len(prefix) :]: weights.get_tensor(k)
            for k in weights.keys()
            if k.startswith(prefix)
        }
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def features(encoder, image):
    if image.shape[1:] != (3, 518, 518):
        raise ValueError("Expected [batch,3,518,518] normalized RGB")
    taps, _ = encoder(image[:, None])
    if len(taps) != 4 or any(x.shape[1:] != (1, 1369, 2048) for x, _ in taps):
        raise ValueError("Unexpected DA3 patch shape")
    return [x[:, 0, :, 1024:].contiguous() for x, _ in taps]
