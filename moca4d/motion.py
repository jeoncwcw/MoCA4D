import math

import torch
from torch import nn
from torch.nn import functional as F

from .layers.box_conditioning import validate_boxes
from .layers.dynamic_pairwise_gmflow import matching_descriptor, position_encoding
from .layers.geometry import centered_motion_transform, grid_and_mask, motion_transform


def roi_align_tokens(feature, boxes, valid, hw, size=7):
    """Aligned ROIAlign, 2x2 bilinear samples/bin, implemented with grid_sample.

    Normalized xyxy boxes map to the feature plane with aligned=True's -0.5
    shift. Border replication matches ROIAlign for boxes within [0,1]. Exclude
    invalid padded features and normalize by interpolated valid mass. Return
    [objects,size*size,channels] and the valid sampling mass per cell.
    """
    validate_boxes(boxes)
    ph, pw = hw
    n = len(boxes)
    if feature.shape[:2] != (n, ph * pw) or valid.shape != (n, ph * pw):
        raise ValueError("ROI feature, box, and validity batches must agree")
    dtype = feature.dtype
    # Four regular sub-bin samples, rather than a single feature at the center.
    axis = (torch.arange(size * 2, device=feature.device, dtype=dtype) + 0.5) / (size * 2)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    unit = torch.stack((xx, yy), -1)[None]
    coordinates = boxes[:, None, None, :2] + unit * (
        boxes[:, None, None, 2:] - boxes[:, None, None, :2]
    )
    sampling_grid = coordinates.to(dtype) * 2 - 1
    mass_map = valid.to(dtype).reshape(n, 1, ph, pw)
    spatial = feature.transpose(1, 2).reshape(n, -1, ph, pw) * mass_map
    sample = F.grid_sample(
        spatial, sampling_grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    mass = F.grid_sample(
        mass_map, sampling_grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    sample = sample.reshape(n, -1, size, 2, size, 2).mean((3, 5))
    mass = mass.reshape(n, 1, size, 2, size, 2).mean((3, 5))
    sample = torch.where(mass > 0, sample / mass.clamp_min(1e-6), torch.zeros_like(sample))
    return sample.flatten(2).transpose(1, 2), mass.flatten(2).squeeze(1)


class SpatialMotionEncoder(nn.Module):
    def __init__(self, feature_dim, descriptor_dim, *, dim=512, heads=8, layers=2, roi_size=7):
        super().__init__()
        self.roi_size = roi_size
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.descriptor_norm = nn.LayerNorm(descriptor_dim)
        self.feature_projection = nn.Linear(feature_dim, dim)
        self.descriptor_projection = nn.Linear(descriptor_dim, dim)
        # Explicit source XY, soft target XY, and box-relative XY.
        self.position_projection = nn.Linear(6, dim)
        self.time_embedding = nn.Embedding(2, dim)
        self.input_norm = nn.LayerNorm(dim)
        # Optional interaction layers must not advance the common-arm RNG
        # stream: tokens-only and interaction arms start with identical reads.
        with torch.random.fork_rng(devices=[]):
            self.layers = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        dim,
                        heads,
                        dim * 4,
                        dropout=0.0,
                        activation="gelu",
                        batch_first=True,
                        norm_first=True,
                    )
                    for _ in range(layers)
                ]
            )
        self.output_norm = nn.LayerNorm(dim)
        a = (torch.arange(roi_size, dtype=torch.float32) + 0.5) / roi_size
        yy, xx = torch.meshgrid(a, a, indexing="ij")
        self.register_buffer(
            "local_xy", torch.stack((xx, yy), -1).reshape(1, -1, 2) * 2 - 1, persistent=False
        )

    def forward(self, features, descriptors, boxes, valids, hw, matching_dim):
        tokens, valid_tokens = [], []
        for time, (feature, desc, box, valid) in enumerate(
            zip(features, descriptors, boxes, valids)
        ):
            # The 314D descriptor already includes source+matched appearance,
            # XY, expected displacement, variance, entropy, confidence, local
            # score stencil and its validity. No new matching is estimated.
            joined, mass = roi_align_tokens(
                torch.cat((feature, desc), -1), box, valid, hw, self.roi_size
            )
            f, d = joined.split((feature.shape[-1], desc.shape[-1]), -1)
            source_xy = d[..., 2 * matching_dim : 2 * matching_dim + 2]
            target_xy = source_xy + d[..., 2 * matching_dim + 2 : 2 * matching_dim + 4]
            geometry = torch.cat(
                (source_xy, target_xy, self.local_xy.expand(len(f), -1, -1)), -1
            )
            z = (
                self.feature_projection(self.feature_norm(f))
                + self.descriptor_projection(self.descriptor_norm(d))
                + self.position_projection(geometry)
                + self.time_embedding.weight[time]
            )
            tokens.append(z)
            valid_tokens.append(mass > 1e-6)
        z = self.input_norm(torch.cat(tokens, 1))
        valid = torch.cat(valid_tokens, 1)
        if (~valid.any(1)).any():
            raise ValueError("Spatial ROI has no valid feature samples")
        z = z.masked_fill(~valid[..., None], 0)
        for layer in self.layers:
            z = layer(z, src_key_padding_mask=~valid)
            z = z.masked_fill(~valid[..., None], 0)
        return self.output_norm(z).masked_fill(~valid[..., None], 0), valid


class ObjectSpatialRead(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0.0, batch_first=True)
        # Only this gate is zero. Attention/projections keep random nonzero
        # initialization so the gate receives a gradient on the first update.
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, object_state, object_pos, spatial, valid):
        memory = self.memory_norm(spatial)
        update = self.attention(
            self.query_norm(object_state) + object_pos,
            memory,
            memory,
            key_padding_mask=~valid,
            need_weights=False,
        )[0]
        return object_state + self.gate.tanh() * update


class MotionBranch(nn.Module):
    """Global camera readout and object queries with one RoI read per decoder block."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.cfg = base.cfg
        self.object_motion = base.object_motion
        self.epsilon = base.epsilon
        self.architecture = base.architecture
        opts = base.matching_options
        descriptor_dim = 2 * opts["dim"] + 8 + 2 * (2 * opts["local_radius"] + 1) ** 2
        dim = base.initial_state.embedding_dim
        self.spatial_encoder = SpatialMotionEncoder(
            base.image_projection.in_features,
            descriptor_dim,
            dim=dim,
            heads=base.cfg["num_heads"],
            layers=0,
            roi_size=7,
        )
        self.spatial_reads = nn.ModuleList(
            [ObjectSpatialRead(dim, base.cfg["num_heads"]) for _ in base.blocks]
        )
        self.checkpoint_forward = True
        self.matching_options = base.matching_options

    def encode_pair(self, *args, **kwargs):
        # The unchanged flow objective trains the same shared matching weights.
        return self.base.encode_pair(*args, **kwargs)

    def encode_pairs(self, previous_feature, current_feature, previous_mask, current_mask):
        """Build a differentiable context within this call; no persistent matching cache."""
        base = self.base
        if previous_mask.shape != current_mask.shape or previous_mask.dtype != torch.bool:
            raise ValueError("Matching requires identical bool image mask shapes")
        b, h, w = previous_mask.shape
        if h % 14 or w % 14:
            raise ValueError("Image dimensions must be divisible by 14")
        ph, pw = h // 14, w // 14
        grid, v0, _ = grid_and_mask(previous_mask, (ph, pw), allow_irregular=True)
        _, v1, _ = grid_and_mask(current_mask, (ph, pw), allow_irregular=True)
        v0, v1 = v0.flatten(1), v1.flatten(1)
        for f, m in ((previous_feature, previous_mask), (current_feature, current_mask)):
            if (
                f.shape != (b, ph * pw, base.image_projection.in_features)
                or not torch.isfinite(f).all()
                or f.device != m.device
            ):
                raise ValueError("Invalid matching feature shape/device/values")
        grid = (grid / grid.new_tensor([w, h])).flatten(0, 1).to(previous_feature.dtype)
        opts = base.matching_options
        pos = position_encoding(grid, opts["dim"])[None]
        x = (base.matching_projection(previous_feature) + pos).masked_fill(~v0[..., None], 0)
        y = (base.matching_projection(current_feature) + pos).masked_fill(~v1[..., None], 0)
        for block in base.matching_blocks:
            x, y = block(x, y, v0, v1)
        x, y = base.matching_norm(x), base.matching_norm(y)
        scores = (x @ y.transpose(1, 2)) / (math.sqrt(x.shape[-1]) * opts["temperature"])
        d0, forward_stats = matching_descriptor(
            scores,
            x,
            y,
            grid,
            v0,
            v1,
            (ph, pw),
            opts["local_radius"],
            opts.get("target_local", False),
        )
        # A separate row softmax of score.T, never transposed P01.
        d1, _ = matching_descriptor(
            scores.transpose(1, 2),
            y,
            x,
            grid,
            v1,
            v0,
            (ph, pw),
            opts["local_radius"],
            opts.get("target_local", False),
        )
        m0 = (previous_feature + base.motion_embedding(d0)).masked_fill(~v0[..., None], 0)
        m1 = (current_feature + base.motion_embedding(d1)).masked_fill(~v1[..., None], 0)
        image0, image1 = base.image_projection(m0), base.image_projection(m1)
        p0 = image0 + base.temporal_embedding.weight[0][None, None]
        p1 = image1 + base.temporal_embedding.weight[1][None, None]
        global_memory = torch.cat((p0, p1), 1)
        valid = torch.cat((v0, v1), 1)
        start = base.object_slice.start
        state = base.initial_state.weight[None, :start].expand(b, -1, -1)
        bias = torch.zeros(
            b, start, global_memory.shape[1], device=state.device, dtype=state.dtype
        )
        bias.masked_fill_(~valid[:, None], -torch.inf)
        bias = bias.repeat_interleave(base.cfg["num_heads"], 0)
        after_cross = []
        for block in base.blocks:
            q = block.norm1(state)
            state = state + block.dropout1(
                block.cross_attention(
                    q, global_memory, global_memory, attn_mask=bias, need_weights=False
                )[0]
            )
            after_cross.append(state)
            q = block.norm2(state)
            state = state + block.dropout2(block.self_attention(q, q, q, need_weights=False)[0])
            state = state + block.dropout3(block.ffn(block.norm3(state)))
        camera_tokens = state[:, base.camera_slice]
        pooled = (
            camera_tokens.mean(1)
            if base.pairwise_readout == "mean"
            else base.camera_pool(camera_tokens)
        )
        A = motion_transform(base.camera_head(base.camera_head_norm(pooled)), base.epsilon)
        return {
            "enhanced0": m0,
            "enhanced1": m1,
            "flow": forward_stats["flow"],
            "descriptor0": d0,
            "descriptor1": d1,
            "image0": image0,
            "image1": image1,
            "valid0": v0,
            "valid1": v1,
            "global_after_cross": torch.stack(after_cross, 1),
            "global_final": state,
            "A": A,
            "hw": (ph, pw),
        }

    def _object_view(self, image, boxes, valid, hw, time):
        """Parent _view after its cached image projection, preserving its prior/bias."""
        ph, pw = hw
        yy, xx = torch.meshgrid(
            (torch.arange(ph, device=image.device) + 0.5) / ph,
            (torch.arange(pw, device=image.device) + 0.5) / pw,
            indexing="ij",
        )
        grid = torch.stack((xx, yy), -1)
        bias = self.base.attention_bias(boxes.float(), grid, valid.reshape(len(boxes), ph, pw))
        if self.base.v2_options["spatial_prior"]:
            spatial = image.transpose(1, 2).reshape(len(boxes), -1, ph, pw)
            image = self.base.spatial_prior(spatial, boxes).flatten(2).transpose(1, 2)
        return image + self.base.temporal_embedding.weight[time][None, None], bias.to(
            image.dtype
        )

    def forward_encoded(
        self,
        context,
        previous_box,
        current_box,
        *,
        previous_center=None,
        pair_index=None,
        return_motion_aux=False,
    ):
        """Read N objects from P differentiable pair contexts."""
        base = self.base
        validate_boxes(previous_box)
        validate_boxes(current_box)
        n, p = len(previous_box), len(context["A"])
        if current_box.shape != previous_box.shape:
            raise ValueError("Both object box batches must agree")
        if pair_index is None:
            if p == 1:
                pair_index = torch.zeros(n, dtype=torch.long, device=previous_box.device)
            elif p == n:
                pair_index = torch.arange(n, device=previous_box.device)
            else:
                raise ValueError("pair_index is required for many-object/many-pair batches")
        if (
            pair_index.shape != (n,)
            or pair_index.dtype != torch.long
            or (pair_index < 0).any()
            or (pair_index >= p).any()
        ):
            raise ValueError("pair_index must be valid Long[Nobjects]")

        def pick(key):
            return context[key][pair_index]

        features = (pick("enhanced0"), pick("enhanced1"))
        descriptors = (pick("descriptor0"), pick("descriptor1"))
        valids = (pick("valid0"), pick("valid1"))
        obj0, bias0 = self._object_view(
            pick("image0"), previous_box, valids[0], context["hw"], 0
        )
        obj1, bias1 = self._object_view(
            pick("image1"), current_box, valids[1], context["hw"], 1
        )
        object_memory = torch.cat((obj0, obj1), 1)
        start = base.object_slice.start
        bias = torch.cat((bias0[:, start:], bias1[:, start:]), -1).repeat_interleave(
            base.cfg["num_heads"], 0
        )
        if base.object_motion["center_conditioning"]:
            if (
                previous_center is None
                or previous_center.shape != (n, 3)
                or not torch.isfinite(previous_center).all()
            ):
                raise ValueError("previous_center must be finite [Nobjects,3]")
        if self.spatial_encoder is not None:
            spatial, spatial_valid = self.spatial_encoder(
                features,
                descriptors,
                (previous_box, current_box),
                valids,
                context["hw"],
                base.matching_options["dim"],
            )
        state = base.initial_state.weight[None, start:].expand(n, -1, -1)
        query_pos = torch.zeros_like(state)
        if base.v2_options["query_box_embedding"]:
            pos0, pos1 = (
                base.box_embedding(previous_box).mean(1),
                base.box_embedding(current_box).mean(1),
            )
            query_pos = (
                query_pos + base.pair_box_projection(torch.cat((pos0, pos1), -1))[:, None]
            )
        if base.object_motion["center_conditioning"]:
            query_pos = (
                query_pos
                + base.center_projection(
                    previous_center.to(state.dtype) / base.object_motion["center_scale"]
                )[:, None]
            )
        for i, block in enumerate(base.blocks):
            query = block.norm1(state) + query_pos
            state = state + block.dropout1(
                block.cross_attention(
                    query, object_memory, object_memory, attn_mask=bias, need_weights=False
                )[0]
            )
            if self.spatial_encoder is not None:
                state = self.spatial_reads[i](state, query_pos, spatial, spatial_valid)
            global_state = context["global_after_cross"][pair_index, i]
            global_content, content = block.norm2(global_state), block.norm2(state)
            keys = torch.cat((global_content, content + query_pos), 1)
            values = torch.cat((global_content, content), 1)
            update = block.self_attention(
                content + query_pos, keys, values, need_weights=False
            )[0]
            state = state + block.dropout2(update)
            state = state + block.dropout3(block.ffn(block.norm3(state)))
        if not torch.isfinite(state).all():
            raise ValueError("Spatial object decoder produced nonfinite queries")
        pooled = state.mean(1) if base.pairwise_readout == "mean" else base.object_pool(state)
        raw_B = base.object_head(base.object_head_norm(pooled))
        mode = base.object_motion["translation_parameterization"]
        B = (
            centered_motion_transform(raw_B, previous_center, base.epsilon)
            if mode == "pivot"
            else motion_transform(raw_B, base.epsilon)
        )
        A = pick("A")
        full_state = torch.cat((pick("global_final"), state), 1)
        if return_motion_aux:
            return (
                A,
                B,
                full_state,
                {
                    "raw_translation": raw_B[..., 6:],
                    "input_center": previous_center,
                    "parameterization": mode,
                },
            )
        return A, B, full_state

    def _forward_impl(
        self,
        previous_feature,
        current_feature,
        previous_box,
        current_box,
        previous_mask,
        current_mask,
        *,
        previous_center=None,
        return_motion_aux=False,
    ):
        arrays = (previous_feature, current_feature, previous_mask, current_mask)
        shared = len(previous_feature) > 1 and all(t.stride(0) == 0 for t in arrays)
        context = self.encode_pairs(*(t[:1] for t in arrays) if shared else arrays)
        return self.forward_encoded(
            context,
            previous_box,
            current_box,
            previous_center=previous_center,
            return_motion_aux=return_motion_aux,
        )

    def forward(self, *args, **kwargs):
        if self.training and torch.is_grad_enabled() and self.checkpoint_forward:
            from torch.utils.checkpoint import checkpoint

            return checkpoint(self._forward_impl, *args, use_reentrant=False, **kwargs)
        return self._forward_impl(*args, **kwargs)
