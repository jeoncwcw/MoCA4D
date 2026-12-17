"""MoCA3D box conditioning, adapted from commit 7abcdda (MIT).

The nine-point embedding and Pre-LN decoder operations retain the official
implementation's order. Spatial-prior dropout zeros the input prior, exactly
as in MoCA3D. Invalid boxes raise instead of clamping their width/height.
"""

import torch
from torch import nn


def validate_boxes(boxes, allow_outside=False):
    """Finite positive xyxy boxes; the model checks actual content intersection."""
    if boxes.ndim != 2 or boxes.shape[1] != 4 or not boxes.is_floating_point():
        raise ValueError(
            f"boxes must be floating [B,4] normalized xyxy; got {boxes.shape}, {boxes.dtype}"
        )
    valid = torch.isfinite(boxes).all(1)
    if not allow_outside:
        valid &= (boxes >= 0).all(1) & (boxes <= 1).all(1)
    valid &= (boxes[:, 2:] > boxes[:, :2]).all(1)
    if not valid.all():
        raise ValueError(
            f"Invalid normalized xyxy boxes at batch indices {(~valid).nonzero().flatten().tolist()}"
        )


class SpatialBoxPrior(nn.Module):
    def __init__(self, channels, cfg):
        super().__init__()
        self.clamp = cfg["clamp"]
        self.dropout = cfg["dropout"]
        self.projection = nn.Sequential(
            nn.Conv2d(cfg["input_channels"], channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
        )
        self.alpha = nn.Parameter(torch.tensor(float(cfg["gate_init_logit"])))

    def forward(self, feature, boxes):
        validate_boxes(boxes, allow_outside=True)
        if feature.ndim != 4 or feature.shape[0] != boxes.shape[0]:
            raise ValueError(
                f"prior requires feature [B,C,H,W] and boxes [B,4]; got {feature.shape}, {boxes.shape}"
            )
        h, w = feature.shape[-2:]
        # Geometry in FP32, including when convolution runs under BF16 autocast.
        boxes = boxes.float()
        y, x = torch.meshgrid(
            (torch.arange(h, device=feature.device, dtype=torch.float32) + 0.5) / h,
            (torch.arange(w, device=feature.device, dtype=torch.float32) + 0.5) / w,
            indexing="ij",
        )
        x1, y1, x2, y2 = boxes[:, :, None, None].unbind(1)
        width, height = x2 - x1, y2 - y1
        prior = torch.stack(
            (
                (x - (x1 + x2) / 2) / width,
                (y - (y1 + y2) / 2) / height,
                (x - x1) / width,
                (y - y1) / height,
            ),
            dim=1,
        ).clamp(-self.clamp, self.clamp)
        if self.training:
            drop = torch.rand((), device=feature.device) < self.dropout
            prior = torch.where(drop, torch.zeros_like(prior), prior)
        return feature + self.alpha.sigmoid() * self.projection(prior)


class BoxEmbedding(nn.Module):
    """Official MoCA3D nine-point sine embedding, [B,4] -> [B,9,D]."""

    def __init__(self, dim, cfg):
        super().__init__()
        self.num_pos_feats = dim // 2
        self.temperature = cfg["temperature"]
        self.scale = cfg["scale"]
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.id_embed = nn.Embedding(9, dim)

    def forward(self, boxes):
        validate_boxes(boxes, allow_outside=True)
        x1, y1, x2, y2 = boxes.float().unbind(-1)
        components = torch.stack((x1, y1, x2, y2, (x1 + x2) / 2, (y1 + y2) / 2), -1)
        indices = [0, 1, 2, 1, 0, 3, 2, 3, 4, 1, 4, 3, 0, 5, 2, 5, 4, 5]
        points = components[:, indices].view(boxes.shape[0], 9, 2)
        frequency = torch.arange(self.num_pos_feats, dtype=torch.float32, device=boxes.device)
        frequency = self.temperature ** (2 * (frequency // 2) / self.num_pos_feats)
        pos = (points * self.scale).unsqueeze(-1) / frequency
        pos = torch.stack((pos[..., 0::2].sin(), pos[..., 1::2].cos()), dim=4).flatten(3)
        return self.mlp(pos.flatten(2)) + self.id_embed.weight.unsqueeze(0)


class BoxAttentionBlock(nn.Module):
    """MoCA3D decoder.forward_pre; image [N,B,D], box [9,B,D].

    This v1 uses DA3's native feature positional encoding and passes no extra
    image_feat_pos. MoCA3D instead re-adds image position to Q/K in each layer;
    these positional injection schemes are not equivalent.
    Padding masks exclude image keys, never box tokens.
    """

    def __init__(self, cfg, *, window_size=0, shift_size=0):
        super().__init__()
        dim, heads, dropout = cfg["hidden_dim"], cfg["num_heads"], cfg["dropout"]
        if window_size < 0 or shift_size < 0 or (shift_size and shift_size >= window_size):
            raise ValueError(
                "Window BCA requires window_size >= 0 and 0 <= shift_size < window_size"
            )
        self.window_size, self.shift_size = window_size, shift_size
        self.register_buffer("_window_mask", torch.empty(0, dtype=torch.bool), persistent=False)
        self._window_hw = None
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout)
        self.linear1 = nn.Linear(dim, cfg["ffn_dim"])
        self.linear2 = nn.Linear(cfg["ffn_dim"], dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def _window_self_attention(self, image, padding_mask, spatial_hw):
        """Swin window/shift partition; retain our QKV, native PE and box cross-attention.

        Letterbox padding can fill entire windows. SDPA handles all-masked rows;
        padded query updates are explicitly zero. No synthetic image keys are added.
        """
        if spatial_hw is None or len(spatial_hw) != 2:
            raise ValueError("Window BCA requires explicit spatial_hw=(H,W)")
        h, w = spatial_hw
        size, shift = self.window_size, self.shift_size
        n, batch, dim = image.shape
        if h <= 0 or w <= 0 or h * w != n or h % size or w % size:
            raise ValueError(
                f"Window BCA: spatial_hw={spatial_hw}, N={n} must form complete {size}x{size} windows"
            )
        x = image.transpose(0, 1).reshape(batch, h, w, dim)
        padding = padding_mask.reshape(batch, h, w)
        if shift:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
            padding = torch.roll(padding, shifts=(-shift, -shift), dims=(1, 2))
        x = (
            x.reshape(batch, h // size, size, w // size, size, dim)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(-1, size * size, dim)
        )
        padding = (
            padding.reshape(batch, h // size, size, w // size, size)
            .permute(0, 1, 3, 2, 4)
            .reshape(-1, size * size)
        )
        attention_mask = None
        if shift:
            if self._window_hw != (h, w) or self._window_mask.device != image.device:
                # Prevent cyclic roll from connecting opposite image boundaries.
                region = torch.zeros((h, w), dtype=torch.int64, device=image.device)
                slices = (slice(0, -size), slice(-size, -shift), slice(-shift, None))
                for row, ys in enumerate(slices):
                    for col, xs in enumerate(slices):
                        region[ys, xs] = 3 * row + col
                region = (
                    region.reshape(h // size, size, w // size, size)
                    .permute(0, 2, 1, 3)
                    .reshape(-1, size * size)
                )
                self._window_mask = region[:, :, None] != region[:, None, :]
                self._window_hw = (h, w)
            attention_mask = self._window_mask.repeat(batch, 1, 1).repeat_interleave(
                self.self_attn.num_heads, dim=0
            )
        tokens = x.transpose(0, 1)
        update = self.self_attn(
            tokens,
            tokens,
            tokens,
            key_padding_mask=padding,
            attn_mask=attention_mask,
            need_weights=False,
        )[0].transpose(0, 1)
        update = update.masked_fill(padding[..., None], 0)
        update = (
            update.reshape(batch, h // size, w // size, size, size, dim)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(batch, h, w, dim)
        )
        if shift:
            update = torch.roll(update, shifts=(shift, shift), dims=(1, 2))
        return update.reshape(batch, n, dim).transpose(0, 1)

    def forward(self, image, box, padding_mask, *, spatial_hw=None):
        if padding_mask.dtype != torch.bool or padding_mask.shape != (
            image.shape[1],
            image.shape[0],
        ):
            raise ValueError(
                f"BCA padding_mask must be bool [B,N]; got {padding_mask.shape}, {padding_mask.dtype}"
            )
        if padding_mask.all(1).any():
            raise ValueError("BCA received a sample with no valid image keys")
        normalized = self.norm1(image)
        if self.window_size:
            update = self._window_self_attention(normalized, padding_mask, spatial_hw)
        else:
            update = self.self_attn(
                normalized, normalized, normalized, key_padding_mask=padding_mask
            )[0]
        image = image + self.dropout1(update)
        update = self.cross_attn(self.norm2(image), box, box)[0]
        image = image + self.dropout2(update)
        update = self.linear2(self.dropout(self.activation(self.linear1(self.norm3(image)))))
        return image + self.dropout3(update)
