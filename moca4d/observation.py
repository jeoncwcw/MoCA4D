import copy

import torch
from torch import nn
from torch.nn import functional as F

from .layers.geometry import grid_and_mask
from .third_party.da3.dualdpt import DualDPT
from .third_party.da3.head_utils import custom_interpolate
from .third_party.sam3.encoder import TransformerEncoderLayer
from .third_party.sam3.geometry_encoders import (
    Prompt,
    SequenceGeometryEncoder,
    concat_padded_sequences,
)
from .third_party.sam3.position_encoding import PositionEmbeddingSine
from .third_party.wilddet3d.ray import generate_rays, rsh_cart_8


def pyramid_masks(valid_mask, levels, token_keep=None):
    ph, pw = valid_mask.shape[-2] // 14, valid_mask.shape[-1] // 14
    sizes = ((ph * 4, pw * 4), (ph * 2, pw * 2), (ph, pw), ((ph + 1) // 2, (pw + 1) // 2))
    padding, keeps = {}, {}
    for level in levels:
        valid = grid_and_mask(valid_mask, sizes[level], allow_irregular=True)[1]
        if token_keep is not None:
            keep = F.interpolate(token_keep.float(), size=sizes[level], mode="nearest").bool()
            combined = valid & keep[:, 0]
            # DA3's downsampled levels can discard the reference mask's last
            # kept patch. Retain one real-content key on that level if needed.
            empty = ~combined.flatten(1).any(1)
            if empty.any():
                first = valid.flatten(1).float().argmax(1)
                keep.flatten(1)[empty, first[empty]] = True
                combined = valid & keep[:, 0]
            keeps[level] = keep
            padding[level] = ~combined.flatten(1)
        else:
            padding[level] = ~valid.flatten(1)
    return padding, keeps if token_keep is not None else None


class QueryDecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(256, 8, dropout=0.1, batch_first=True)
        self.prompt_attn = nn.MultiheadAttention(256, 8, dropout=0.1, batch_first=True)
        self.image_attn = nn.MultiheadAttention(256, 8, dropout=0.1, batch_first=True)
        self.norms = nn.ModuleList([nn.LayerNorm(256) for _ in range(4)])
        self.ffn = nn.Sequential(
            nn.Linear(256, 2048), nn.ReLU(), nn.Dropout(0.1), nn.Linear(2048, 256)
        )
        self.drop = nn.Dropout(0.1)

    def forward(self, q, p, image, pad, pos):
        q = self.norms[0](q + self.drop(self.self_attn(q, q, q, need_weights=False)[0]))
        q = self.norms[1](q + self.drop(self.prompt_attn(q, p, p, need_weights=False)[0]))
        q = self.norms[2](
            q
            + self.drop(
                self.image_attn(
                    q, image + pos, image, key_padding_mask=pad, need_weights=False
                )[0]
            )
        )
        return self.norms[3](q + self.drop(self.ffn(q)))


class Prompt3DQueryLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(256, 8, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(256, 1, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(256, 1024), nn.ReLU(), nn.Dropout(0.0), nn.Linear(1024, 256)
        )
        self.norms = nn.ModuleList([nn.LayerNorm(256) for _ in range(3)])

    def forward(self, q, memory, pad=None):
        q = self.norms[0](q + self.self_attn(q, q, q, need_weights=False)[0])
        q = self.norms[1](
            q + self.cross_attn(q, memory, memory, key_padding_mask=pad, need_weights=False)[0]
        )
        return self.norms[2](q + self.ffn(q))


class CuboidQueryHead(nn.Module):
    def __init__(
        self,
        base_head,
        box_conditioning=True,
        decoder_layers=2,
        depth_conditioning=False,
        memory_grid=None,
    ):
        super().__init__()
        if decoder_layers not in (2, 6):
            raise ValueError("decoder_layers must be 2 or 6")
        self.observation = base_head.observation

        # The query decoder supplies the geometry and confidence heads.
        del self.observation.heads
        self.image_size = base_head.image_size
        self.levels = base_head.levels
        self.box_conditioning = bool(box_conditioning)
        self.depth_conditioning = bool(depth_conditioning)
        self.memory_grid = memory_grid
        if memory_grid is not None and (not isinstance(memory_grid, int) or memory_grid <= 0):
            raise ValueError("memory_grid must be a positive integer or None")
        self.image_projection = nn.Conv2d(128, 256, 1)
        geo_layer = TransformerEncoderLayer(
            activation="relu",
            d_model=256,
            dim_feedforward=2048,
            dropout=0.1,
            pos_enc_at_attn=False,
            pre_norm=True,
            self_attention=nn.MultiheadAttention(256, 8, dropout=0.1),
            pos_enc_at_cross_attn_queries=False,
            pos_enc_at_cross_attn_keys=True,
            cross_attention=nn.MultiheadAttention(256, 8, dropout=0.1),
        )
        self.pos_enc = PositionEmbeddingSine(256, normalize=True)
        self.prompt_encoder = SequenceGeometryEncoder(
            encode_boxes_as_points=False,
            points_direct_project=True,
            points_pool=True,
            points_pos_enc=True,
            boxes_direct_project=True,
            boxes_pool=True,
            boxes_pos_enc=True,
            d_model=256,
            pos_enc=self.pos_enc,
            num_layers=3,
            layer=geo_layer,
            add_cls=True,
            add_post_encode_proj=True,
            use_act_ckpt=False,
        )
        self.query = nn.Embedding(1, 256)
        self.decoder = nn.ModuleList([QueryDecoderLayer() for _ in range(decoder_layers)])
        self.ray_project = nn.Sequential(
            nn.LayerNorm(81), nn.Linear(81, 324), nn.GELU(), nn.Linear(324, 256)
        )
        self.camera = Prompt3DQueryLayer()
        if self.depth_conditioning:
            self.depth_adapter = nn.Linear(1024, 256)
            self.depth_project = nn.Sequential(
                nn.LayerNorm(256), nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 256)
            )
            self.depth = Prompt3DQueryLayer()
        self.regression = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 12)
        )
        self.confidence = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1)
        )
        # Each decoder output gets an independent copy, matching WildDet3D.
        self.ray_project = nn.ModuleList(
            [copy.deepcopy(self.ray_project) for _ in range(decoder_layers)]
        )
        self.camera = nn.ModuleList([copy.deepcopy(self.camera) for _ in range(decoder_layers)])
        self.regression = nn.ModuleList(
            [copy.deepcopy(self.regression) for _ in range(decoder_layers)]
        )
        self.confidence = nn.ModuleList(
            [copy.deepcopy(self.confidence) for _ in range(decoder_layers)]
        )
        if self.depth_conditioning:
            self.depth_project = nn.ModuleList(
                [copy.deepcopy(self.depth_project) for _ in range(decoder_layers)]
            )
            self.depth = nn.ModuleList(
                [copy.deepcopy(self.depth) for _ in range(decoder_layers)]
            )
        # Upstream transformer uses Xavier initialization, without identity bias.
        for module in (
            self.image_projection,
            self.prompt_encoder,
            self.decoder,
            self.ray_project,
            self.camera,
            self.regression,
            self.confidence,
        ):
            for p in module.parameters():
                if p.ndim > 1:
                    nn.init.xavier_uniform_(p)
        if self.depth_conditioning:
            for module in (self.depth_adapter, self.depth_project, self.depth):
                for p in module.parameters():
                    if p.ndim > 1:
                        nn.init.xavier_uniform_(p)

    def _image(self, features, boxes, valid_mask):
        obs = self.observation
        size = self.image_size
        batch = boxes.shape[0]
        side = size // obs.patch_size
        padding, keeps = pyramid_masks(valid_mask, self.levels)
        box_tokens = obs.box_embedding(boxes).transpose(0, 1) if self.box_conditioning else None
        pyramid = []
        for level, feature in enumerate(features):
            x = obs.native.norm(feature).transpose(1, 2).reshape(batch, -1, side, side)
            x = obs.native.projects[level](x)
            x = DualDPT._add_pos_embed(obs.native, x, size, size)
            x = obs.native.resize_layers[level](x)
            x = getattr(obs.native.scratch, f"layer{level + 1}_rn")(x)
            if self.box_conditioning:
                x = obs.priors[level](x, boxes)
            key = str(level)
            if key in obs.bca:
                if keeps is not None:
                    level_keep = keeps[level]
                    if (
                        level_keep.shape != (batch, 1, *x.shape[-2:])
                        or level_keep.dtype != torch.bool
                    ):
                        raise ValueError("Token keep mask must match the pyramid level")
                    x = x * level_keep.to(x.dtype)
                h, w = x.shape[-2:]
                t = x.flatten(2).permute(2, 0, 1)
                if key in obs.bca_in:
                    t = obs.bca_in[key](t)
                for block in obs.bca[key]:
                    if self.box_conditioning:
                        t = block(t, box_tokens, padding[level], spatial_hw=(h, w))
                    else:
                        n = block.norm1(t)
                        u = (
                            block._window_self_attention(n, padding[level], (h, w))
                            if block.window_size
                            else block.self_attn(
                                n, n, n, key_padding_mask=padding[level], need_weights=False
                            )[0]
                        )
                        t = t + block.dropout1(u)
                        t = t + block.dropout3(
                            block.linear2(
                                block.dropout(block.activation(block.linear1(block.norm3(t))))
                            )
                        )
                if key in obs.bca_out:
                    t = obs.bca_out[key](t)
                x = t.permute(1, 2, 0).reshape(batch, x.shape[1], h, w)
            pyramid.append(x)
        l1, l2, l3, l4 = pyramid
        s = obs.native.scratch
        x = s.refinenet4(l4, size=l3.shape[-2:])
        x = s.refinenet3(x, l3, size=l2.shape[-2:])
        x = s.refinenet2(x, l2, size=l1.shape[-2:])
        x = s.refinenet1(x, l1)
        x = s.output_conv1(x)
        x = custom_interpolate(
            x, (size // obs.stride, size // obs.stride), mode="bilinear", align_corners=True
        )
        x = DualDPT._add_pos_embed(obs.native, x, size, size)
        if self.memory_grid is not None:
            x = F.interpolate(
                x,
                size=(self.memory_grid, self.memory_grid),
                mode="bilinear",
                align_corners=False,
            )
        return self.image_projection(x)

    def _encode_prompt(self, prompt, memory, pos, pad, h, w):
        # Same SequenceGeometryEncoder box path; explicitly pass the image padding
        # mask to its layers (the upstream forward omits this optional argument).
        enc = self.prompt_encoder
        image = enc.img_pre_norm(memory).permute(1, 2, 0).reshape(memory.shape[1], 256, h, w)
        points, pm = enc._encode_points(
            prompt.point_embeddings, prompt.point_mask, prompt.point_labels, image
        )
        boxes, bm = enc._encode_boxes(
            prompt.box_embeddings, prompt.box_mask, prompt.box_labels, image
        )
        out, mask = concat_padded_sequences(points, pm, boxes, bm)
        cls = enc.cls_embed.weight.view(1, 1, 256).expand(1, memory.shape[1], 256)
        out, mask = concat_padded_sequences(
            out,
            mask,
            cls,
            torch.zeros(memory.shape[1], 1, dtype=torch.bool, device=memory.device),
        )
        out = enc.norm(enc.final_proj(out))
        for layer in enc.encode:
            out = layer(
                tgt=out,
                memory=memory,
                tgt_key_padding_mask=mask,
                memory_key_padding_mask=pad,
                pos=pos,
            )
        return enc.encode_norm(out)

    def forward(self, features, boxes, valid_mask, K_canvas, return_all=False):
        image = self._image(features, boxes, valid_mask)
        b, _, h, w = image.shape
        pad = ~F.interpolate(valid_mask[:, None].float(), size=(h, w), mode="nearest")[
            :, 0
        ].bool().flatten(1)
        memory = image.flatten(2).permute(2, 0, 1)
        pos = self.pos_enc(image).flatten(2).permute(2, 0, 1)
        xy = (boxes[:, :2] + boxes[:, 2:]) / 2
        wh = boxes[:, 2:] - boxes[:, :2]
        prompt = Prompt(box_embeddings=torch.cat((xy, wh), -1).unsqueeze(0))
        encoded = self._encode_prompt(prompt, memory, pos, pad, h, w)
        q = self.query.weight.unsqueeze(0).expand(b, -1, -1)
        states = []
        for layer in self.decoder:
            q = layer(
                q, encoded.transpose(0, 1), memory.transpose(0, 1), pad, pos.transpose(0, 1)
            )
            states.append(q)
        side = self.image_size // 14
        rays, _ = generate_rays(K_canvas.float(), (self.image_size, self.image_size))
        rays = F.normalize(
            F.interpolate(
                rays.reshape(b, self.image_size, self.image_size, 3).permute(0, 3, 1, 2),
                size=(side, side),
                mode="bilinear",
                align_corners=False,
            ),
            dim=1,
        ).permute(0, 2, 3, 1)
        ray = rsh_cart_8(rays).reshape(b, side * side, 81)
        ray_pad = ~F.interpolate(
            valid_mask[:, None].float(), size=(side, side), mode="nearest"
        )[:, 0].bool().flatten(1)
        dep = self.depth_adapter(features[-1]) if self.depth_conditioning else None
        indices = range(len(states)) if self.training or return_all else [len(states) - 1]
        predictions = []
        for index in indices:
            conditioned = self.camera[index](
                states[index], self.ray_project[index](ray), ray_pad
            )
            if self.depth_conditioning:
                conditioned = self.depth[index](
                    conditioned, self.depth_project[index](dep), ray_pad
                )
            predictions.append(
                {
                    "raw": self.regression[index](conditioned[:, 0]),
                    "confidence": self.confidence[index](conditioned[:, 0]),
                }
            )
        result = dict(predictions[-1])
        if self.training or return_all:
            result["aux_outputs"] = predictions[:-1]
        return result
