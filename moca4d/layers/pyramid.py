import torch
from torch import nn
from torch.nn import functional as F

from .box_conditioning import BoxAttentionBlock, BoxEmbedding, SpatialBoxPrior


class Observation(nn.Module):
    def __init__(self, native_dpt, cfg, *, precision):
        super().__init__()
        if precision not in ("fp32", "bf16", "fp16"):
            raise ValueError(f"Unsupported Observation precision: {precision!r}")
        self.precision = precision
        self.native = native_dpt
        self.stride = cfg["output_stride"]
        self.patch_size = native_dpt.patch_size
        self.depth_epsilon = cfg["depth"]["epsilon"]
        self.priors = nn.ModuleList(
            [SpatialBoxPrior(cfg["fusion_channels"], cfg["box_prior"]) for _ in range(4)]
        )
        self.box_embedding = BoxEmbedding(cfg["bca"]["hidden_dim"], cfg["box_embedding"])
        window = cfg["bca"].get("window_attention")
        self.bca = nn.ModuleDict(
            {
                str(level): nn.ModuleList(
                    [
                        BoxAttentionBlock(
                            cfg["bca"],
                            window_size=window["size"]
                            if window and level in window["pyramid_levels"]
                            else 0,
                            shift_size=window["shift_size"]
                            if window and level in window["pyramid_levels"] and index % 2
                            else 0,
                        )
                        for index in range(cfg["bca"]["blocks_per_level"])
                    ]
                )
                for level in cfg["bca"]["pyramid_levels"]
            }
        )
        # Empty for the original width: legacy state_dict keys stay unchanged.
        self.bca_in, self.bca_out = nn.ModuleDict(), nn.ModuleDict()
        dim, channels = cfg["bca"]["hidden_dim"], cfg["fusion_channels"]
        if dim != channels:
            for level in self.bca:
                self.bca_in[level] = nn.Linear(channels, dim)
                self.bca_out[level] = nn.Linear(dim, channels)
        # Original YAMLs use one width; the head-96 experiment names every head.
        widths = cfg["head_hidden_channels"]
        self.heads = nn.ModuleDict()
        for name, channels in {
            "heatmap_logits": 8,
            "offsets": 16,
            "depth": 8,
            "confidence_logits": 8,
        }.items():
            hidden = widths[name] if isinstance(widths, dict) else widths
            self.heads[name] = nn.Sequential(
                nn.Conv2d(cfg["neck_channels"], hidden, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(hidden, channels, 1),
            )
        if "head_init" in cfg:
            # MoCA3D DenseHeads: zero Conv biases, then a sparse heatmap prior.
            # Leave pretrained DPT and the existing Conv weight initialization intact.
            for module in self.heads.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.constant_(module.bias, cfg["head_init"]["conv_bias"])
            nn.init.constant_(
                self.heads["heatmap_logits"][-1].bias, cfg["head_init"]["heatmap_bias"]
            )


class PaddedWindowBoxAttention(BoxAttentionBlock):
    """Keep native window/shift attention on non-divisible pyramid dimensions.

    Only window self-attention sees synthetic pixels, always masked as keys.
    Cropping precedes the residual, box cross-attention and feed-forward paths.
    Divisible shapes execute the original method without any modification.
    """

    def _window_self_attention(self, image, padding_mask, spatial_hw):
        if spatial_hw is None or len(spatial_hw) != 2:
            return super()._window_self_attention(image, padding_mask, spatial_hw)
        height, width = spatial_hw
        if height <= 0 or width <= 0 or height * width != image.shape[0]:
            return super()._window_self_attention(image, padding_mask, spatial_hw)
        pad_h, pad_w = (-height) % self.window_size, (-width) % self.window_size
        if not pad_h and not pad_w:
            return super()._window_self_attention(image, padding_mask, spatial_hw)
        _, batch, channels = image.shape
        spatial = image.permute(1, 2, 0).reshape(batch, channels, height, width)
        padded = F.pad(spatial, (0, pad_w, 0, pad_h)).flatten(2).permute(2, 0, 1)
        padding = F.pad(
            padding_mask.reshape(batch, height, width), (0, pad_w, 0, pad_h), value=True
        )
        result = super()._window_self_attention(
            padded, padding.flatten(1), (height + pad_h, width + pad_w)
        )
        result = result.permute(1, 2, 0).reshape(batch, channels, height + pad_h, width + pad_w)
        return result[:, :, :height, :width].flatten(2).permute(2, 0, 1)


def _adapt_window_blocks(observation, block_config):
    for blocks in observation.bca.values():
        for index, block in enumerate(blocks):
            if not block.window_size:
                continue
            # Reuse exactly the already initialized tensors and RNG position;
            # the adaptation adds no parameters and preserves state_dict keys.
            with torch.random.fork_rng(devices=[]):
                replacement = PaddedWindowBoxAttention(
                    block_config, window_size=block.window_size, shift_size=block.shift_size
                )
            replacement.load_state_dict(block.state_dict(), strict=True)
            blocks[index] = replacement
