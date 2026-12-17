"""Bidirectional patch matching and the correspondence descriptor."""

import math

import torch
from torch import nn

from .dynamic_pairwise_v2 import PairwiseDynamicV2
from .geometry import grid_and_mask


def validate_matching_options(options):
    keys = {"dim", "layers", "heads", "ffn_multiplier", "local_radius", "temperature"}
    if not isinstance(options, dict) or set(options) not in (
        keys,
        keys | {"checkpoint_matching"},
    ):
        raise ValueError("gmflow_matching requires " + ", ".join(sorted(keys)))
    if "checkpoint_matching" in options and type(options["checkpoint_matching"]) is not bool:
        raise ValueError("checkpoint_matching must be bool")
    for key in keys - {"temperature"}:
        if type(options[key]) is not int or options[key] < (0 if key == "local_radius" else 1):
            raise ValueError("Invalid gmflow_matching." + key)
    if options["dim"] % 4 or options["dim"] % options["heads"]:
        raise ValueError("Matching dim must be divisible by four and heads")
    if options["local_radius"] > 4:
        raise ValueError("local_radius must be <=4")
    t = options["temperature"]
    if type(t) not in (int, float) or not math.isfinite(t) or t <= 0:
        raise ValueError("Matching temperature must be finite and positive")


def position_encoding(grid, dim):
    """Fixed 2-D sinusoidal encoding on normalized cell-center coordinates."""
    frequencies = 10000 ** (
        -torch.arange(dim // 4, device=grid.device, dtype=grid.dtype) / (dim // 4)
    )
    phase = grid[..., None] * (2 * math.pi) * frequencies
    return torch.cat((phase.sin(), phase.cos()), -1).flatten(-2)


class CrossFrameBlock(nn.Module):
    """Both image streams updated symmetrically: pre-LN self -> cross -> FFN."""

    def __init__(self, dim, heads, expansion):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attention = nn.MultiheadAttention(dim, heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(dim, heads, dropout=0.0, batch_first=True)
        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * expansion), nn.GELU(), nn.Linear(dim * expansion, dim)
        )

    def forward(self, x, y, valid_x, valid_y):
        def self_update(a, valid):
            q = self.norm1(a)
            return (
                a + self.self_attention(q, q, q, key_padding_mask=~valid, need_weights=False)[0]
            )

        x, y = self_update(x, valid_x), self_update(y, valid_y)
        qx, qy = self.norm2(x), self.norm2(y)
        # Both directions read the same pre-cross-update pair.
        dx = self.cross_attention(qx, qy, qy, key_padding_mask=~valid_y, need_weights=False)[0]
        dy = self.cross_attention(qy, qx, qx, key_padding_mask=~valid_x, need_weights=False)[0]
        x, y = x + dx, y + dy
        x, y = x + self.ffn(self.norm3(x)), y + self.ffn(self.norm3(y))
        return x.masked_fill(~valid_x[..., None], 0), y.masked_fill(~valid_y[..., None], 0)


def matching_descriptor(
    scores, source, target, grid, source_valid, target_valid, hw, radius, target_local=False
):
    """Continuous matching plus a local score stencil; no argmax or detach.

    Direction is source->target. grid is normalized [x,y]; flow/variance use
    those units. Local scores use row-relative log probability, not spatial
    interpolation of an argmax. Invalid entries have zero value AND mask=0.
    """
    h, w = hw
    masked = scores.masked_fill(~target_valid[:, None], -torch.inf)
    probability = masked.softmax(-1)
    endpoint = probability @ grid
    flow = endpoint - grid
    variance = ((probability @ grid.square()) - endpoint.square()).clamp_min(0)
    entropy = -(probability * probability.clamp_min(1e-12).log()).sum(-1, keepdim=True)
    normalizer = target_valid.sum(-1).clamp_min(2).to(scores.dtype).log()[:, None, None]
    entropy = entropy / normalizer
    confidence = probability.max(-1, keepdim=True).values
    matched = probability @ target
    yy, xx = torch.meshgrid(
        torch.arange(h, device=scores.device),
        torch.arange(w, device=scores.device),
        indexing="ij",
    )
    offsets = torch.arange(-radius, radius + 1, device=scores.device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
    y = yy.flatten()[:, None] + dy.flatten()
    x = xx.flatten()[:, None] + dx.flatten()
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    index = (y.clamp(0, h - 1) * w + x.clamp(0, w - 1))[None].expand(len(scores), -1, -1)
    local_valid = inside[None] & target_valid[:, None].expand(-1, h * w, -1).gather(-1, index)
    # Relative logits keep the 5x5 pattern even if global matching is multimodal.
    local = scores.gather(-1, index) - masked.logsumexp(-1, keepdim=True)
    local = local.masked_fill(~local_valid, 0)
    if target_local:
        from torch.nn import functional as F

        # Sample row-relative logits around the soft expected target location.
        offsets_xy = torch.stack((dx.flatten() / w, dy.flatten() / h), -1)
        sample = endpoint[:, :, None, :] + offsets_xy[None, None]
        sample_grid = (sample * 2 - 1).reshape(len(scores) * h * w, 1, -1, 2)
        finite_logp = (scores - masked.logsumexp(-1, keepdim=True)).masked_fill(
            ~target_valid[:, None], 0
        )
        local = F.grid_sample(
            finite_logp.reshape(-1, 1, h, w), sample_grid, align_corners=False
        ).reshape(len(scores), h * w, -1)
        vm = target_valid[:, None].expand(-1, h * w, -1).float().reshape(-1, 1, h, w)
        sampled_valid = F.grid_sample(vm, sample_grid, align_corners=False).reshape_as(local)
        local_valid = (
            (sampled_valid >= 1 - 1e-6)
            & (sample[..., 0] >= 0.5 / w)
            & (sample[..., 0] <= 1 - 0.5 / w)
            & (sample[..., 1] >= 0.5 / h)
            & (sample[..., 1] <= 1 - 0.5 / h)
        )
        local = local.masked_fill(~local_valid, 0)
    local_valid = local_valid & source_valid[..., None]
    descriptor = torch.cat(
        (
            source,
            matched,
            grid[None].expand(len(scores), -1, -1),
            flow,
            variance,
            entropy,
            confidence,
            local,
            local_valid.to(scores.dtype),
        ),
        -1,
    )
    descriptor = descriptor.masked_fill(~source_valid[..., None], 0)
    return descriptor, {
        "flow": flow,
        "entropy": entropy,
        "confidence": confidence,
        "probability": probability,
        "log_probability": masked.log_softmax(-1),
        "local_scores": local,
        "local_valid": local_valid,
    }


class PairwiseDynamicGMFlow(PairwiseDynamicV2):
    def __init__(self, cfg, *, gmflow_matching, **kwargs):
        validate_matching_options(gmflow_matching)
        super().__init__(cfg, **kwargs)
        self.variant = "gmflow_matching_v1"
        self.collect_matching_statistics = False
        self.matching_statistics = {}
        self.matching_options = dict(gmflow_matching)
        opts = self.matching_options
        dim, inlet = opts["dim"], self.image_projection.in_features
        self.matching_projection = nn.Linear(inlet, dim)
        self.matching_blocks = nn.ModuleList(
            [
                CrossFrameBlock(dim, opts["heads"], opts["ffn_multiplier"])
                for _ in range(opts["layers"])
            ]
        )
        self.matching_norm = nn.LayerNorm(dim)
        descriptor_dim = 2 * dim + 8 + 2 * (2 * opts["local_radius"] + 1) ** 2
        self.motion_embedding = nn.Sequential(
            nn.Linear(descriptor_dim, dim), nn.GELU(), nn.Linear(dim, inlet)
        )

    def encode_pair(
        self,
        previous_feature,
        current_feature,
        previous_mask,
        current_mask,
        *,
        return_matching=False,
    ):
        """Box-independent encoding. Can be reused for multiple object readouts.

        Reuse only within the same graph/optimizer step; never cache detached
        trainable memories across steps. return_matching is diagnostic opt-in.
        """
        if previous_mask.shape != current_mask.shape:
            raise ValueError("Matching requires equal image grids in both frames")
        b, h, w = previous_mask.shape
        if h % 14 or w % 14:
            raise ValueError("Image dimensions must be divisible by14")
        ph, pw = h // 14, w // 14
        grid, v0, _ = grid_and_mask(previous_mask, (ph, pw), allow_irregular=True)
        _, v1, _ = grid_and_mask(current_mask, (ph, pw), allow_irregular=True)
        v0, v1 = v0.flatten(1), v1.flatten(1)
        for feature, mask in (
            (previous_feature, previous_mask),
            (current_feature, current_mask),
        ):
            if (
                feature.shape != (b, ph * pw, self.image_projection.in_features)
                or not torch.isfinite(feature).all()
            ):
                raise ValueError("Invalid matching feature shape or values")
            if feature.device != mask.device:
                raise ValueError("Matching feature/mask device mismatch")
        grid = (grid / grid.new_tensor([w, h])).flatten(0, 1).to(previous_feature.dtype)
        pos = position_encoding(grid, self.matching_options["dim"])[None]
        x = (self.matching_projection(previous_feature) + pos).masked_fill(~v0[..., None], 0)
        y = (self.matching_projection(current_feature) + pos).masked_fill(~v1[..., None], 0)
        for block in self.matching_blocks:
            x, y = block(x, y, v0, v1)
        x, y = self.matching_norm(x), self.matching_norm(y)
        scores = (x @ y.transpose(1, 2)) / (
            math.sqrt(x.shape[-1]) * self.matching_options["temperature"]
        )
        d0, stats0 = matching_descriptor(
            scores,
            x,
            y,
            grid,
            v0,
            v1,
            (ph, pw),
            self.matching_options["local_radius"],
            self.matching_options.get("target_local", False),
        )
        # Reverse probabilities MUST be row-softmax(scores.T), not probability.T.
        d1, stats1 = matching_descriptor(
            scores.transpose(1, 2),
            y,
            x,
            grid,
            v1,
            v0,
            (ph, pw),
            self.matching_options["local_radius"],
            self.matching_options.get("target_local", False),
        )
        if self.collect_matching_statistics:
            with torch.no_grad():
                values = {}
                for name, stats, valid in (("forward", stats0, v0), ("backward", stats1, v1)):
                    values[f"matching_{name}_entropy"] = stats["entropy"][valid].detach().mean()
                    values[f"matching_{name}_confidence"] = (
                        stats["confidence"][valid].detach().mean()
                    )
                    values[f"matching_{name}_flow_normalized_mean_square"] = (
                        stats["flow"][valid].detach().square().mean()
                    )
                self.matching_statistics = values
        memory0 = (previous_feature + self.motion_embedding(d0)).masked_fill(~v0[..., None], 0)
        memory1 = (current_feature + self.motion_embedding(d1)).masked_fill(~v1[..., None], 0)
        result = (memory0, memory1)
        return (result, (stats0, stats1)) if return_matching else result
