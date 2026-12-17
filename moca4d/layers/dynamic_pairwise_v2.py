"""Box-conditioned two-view motion decoder; opt-in, no persistent state.

Reuse Observation's SpatialBoxPrior and nine-point BoxEmbedding. Object
queries see box-conditioned image memory; camera/register queries see clean
global memory and cannot read object queries. A remains independent of the
target box and optional previous cuboid state at fixed weights (eval / dropout=0).
This is a task-specific adaptation, not a reproduction of DETR/MonoDGP.
"""

import math

import torch
from torch import nn

from .box_conditioning import BoxEmbedding, SpatialBoxPrior
from .dynamics import Dynamic, StateBlock


def validate_v2_options(options):
    if not isinstance(options, dict) or set(options) != {
        "spatial_prior",
        "query_box_embedding",
        "prior_dropout",
    }:
        raise ValueError(
            "pairwise_v2 requires spatial_prior, query_box_embedding, prior_dropout"
        )
    if any(type(options[k]) is not bool for k in ("spatial_prior", "query_box_embedding")):
        raise ValueError("pairwise_v2 switches must be bool")
    p = options["prior_dropout"]
    if type(p) not in (int, float) or not 0 <= p < 1:
        raise ValueError("pairwise_v2.prior_dropout must be in [0,1)")


def validate_object_motion_options(options):
    """Normalize the opt-in object coordinates without changing old defaults."""
    defaults = {
        "center_conditioning": False,
        "translation_parameterization": "origin",
        "center_scale": 1.0,
    }
    geometry_defaults = {
        "geometry_conditioning": "none",
        "geometry_scale": 1.0,
        "geometry_detach": True,
    }
    roi_defaults = {"roi_conditioning": "none", "roi_grid_size": 3}
    if options is None:
        return defaults
    if not isinstance(options, dict) or not set(options).issubset(
        defaults.keys() | geometry_defaults.keys() | roi_defaults.keys()
    ):
        raise ValueError(
            "object_motion accepts center_conditioning, translation_parameterization, center_scale, "
            "geometry_conditioning, geometry_scale, geometry_detach, roi_conditioning, roi_grid_size"
        )
    result = {**defaults, **options}
    if type(result["center_conditioning"]) is not bool:
        raise ValueError("object_motion.center_conditioning must be bool")
    if type(result["translation_parameterization"]) is not str or result[
        "translation_parameterization"
    ] not in ("origin", "pivot"):
        raise ValueError("object_motion.translation_parameterization must be origin or pivot")
    scale = result["center_scale"]
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("object_motion.center_scale must be finite and positive")
    if result["translation_parameterization"] == "pivot" and not result["center_conditioning"]:
        raise ValueError("Pivot displacement requires center_conditioning")
    # Legacy normalized configs are checkpoint contracts: absent geometry
    # options must retain their original three keys, not gain new defaults.
    if geometry_defaults.keys() & options.keys():
        result = {**geometry_defaults, **result}
        mode = result["geometry_conditioning"]
        if type(mode) is not str or mode not in ("none", "zero", "edges"):
            raise ValueError("object_motion.geometry_conditioning must be none, zero or edges")
        scale = result["geometry_scale"]
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("object_motion.geometry_scale must be finite and positive")
        if type(result["geometry_detach"]) is not bool:
            raise ValueError("object_motion.geometry_detach must be bool")
        if mode != "none" and not result["center_conditioning"]:
            raise ValueError("Geometry conditioning requires center_conditioning")
    if roi_defaults.keys() & options.keys():
        result = {**roi_defaults, **result}
        if type(result["roi_conditioning"]) is not str or result["roi_conditioning"] not in (
            "none",
            "zero",
            "roi",
        ):
            raise ValueError("roi_conditioning must be none, zero or roi")
        if type(result["roi_grid_size"]) is not int or result["roi_grid_size"] != 3:
            raise ValueError("This pilot fixes roi_grid_size=3")
    return result


class BoxQueryBlock(StateBlock):
    """Pre-LN cross -> self -> FFN, retaining baseline ordering/widths.

    Query position enters Q of cross attention, Q/K of self attention, never
    the value residual. Global queries cannot receive target-conditioned data.
    Cross attention weights are shared between global and object readouts.
    """

    def forward(
        self, state, global_memory, object_memory, query_pos, bias, object_start, self_mask
    ):
        query = self.norm1(state) + query_pos
        global_update = self.cross_attention(
            query[:, :object_start],
            global_memory,
            global_memory,
            attn_mask=bias[:, :object_start],
            need_weights=False,
        )[0]
        object_update = self.cross_attention(
            query[:, object_start:],
            object_memory,
            object_memory,
            attn_mask=bias[:, object_start:],
            need_weights=False,
        )[0]
        state = state + self.dropout1(torch.cat((global_update, object_update), 1))
        content = self.norm2(state)
        query = content + query_pos
        update = self.self_attention(
            query, query, content, attn_mask=self_mask, need_weights=False
        )[0]
        state = state + self.dropout2(update)
        return state + self.dropout3(self.ffn(self.norm3(state)))


class MeanInitializedConcatPool(nn.Linear):
    """Learn token-specific channel mixing, starting from arithmetic mean.

    Preserve the RNG stream: adding this readout must not change the shared
    decoder or the GMFlow modules initialized after this constructor.
    """

    def __init__(self, tokens, dim):
        with torch.random.fork_rng(devices=[]):
            super().__init__(tokens * dim, dim)
        self.tokens, self.dim = tokens, dim
        with torch.no_grad():
            self.weight.copy_(torch.eye(dim).repeat(1, tokens) / tokens)
            self.bias.zero_()

    def forward(self, tokens):
        if tokens.shape[-2:] != (self.tokens, self.dim):
            raise ValueError("Unexpected token readout shape")
        return super().forward(tokens.flatten(-2))


class PairwiseDynamicV2(Dynamic):
    def __init__(
        self, cfg, *, pairwise_v2, pairwise_readout="mean", object_motion=None, **kwargs
    ):
        validate_v2_options(pairwise_v2)
        motion_options = validate_object_motion_options(object_motion)
        super().__init__(cfg, **kwargs)
        if self.architecture != "pairwise":
            raise ValueError("PairwiseDynamicV2 requires temporal.architecture=pairwise")
        self.variant = "box_query_v2"
        if pairwise_readout not in ("mean", "concat_projection"):
            raise ValueError("Invalid pairwise_readout")
        self.pairwise_readout = pairwise_readout
        if pairwise_readout == "concat_projection":
            self.camera_pool = MeanInitializedConcatPool(
                self.cfg["camera_tokens"], self.initial_state.embedding_dim
            )
            self.object_pool = MeanInitializedConcatPool(
                self.cfg["object_tokens"], self.initial_state.embedding_dim
            )
        self.v2_options = dict(pairwise_v2)
        dim = self.initial_state.embedding_dim
        self.temporal_embedding = nn.Embedding(2, dim)
        self.blocks = nn.ModuleList([BoxQueryBlock(self.cfg) for _ in self.blocks])
        # Remove the legacy uniform image-token box offset entirely.
        del self.box_embedding
        if pairwise_v2["query_box_embedding"]:
            self.box_embedding = BoxEmbedding(dim, cfg["model"]["observation"]["box_embedding"])
            # Ordered previous/current geometry; time order is not pooled away.
            self.pair_box_projection = nn.Linear(2 * dim, dim)
        if pairwise_v2["spatial_prior"]:
            prior = dict(cfg["model"]["observation"]["box_prior"])
            prior["dropout"] = pairwise_v2["prior_dropout"]
            self.spatial_prior = SpatialBoxPrior(dim, prior)
        count, start = self.initial_state.num_embeddings, self.object_slice.start
        mask = torch.zeros(count, count, dtype=torch.bool)
        mask[:start, start:] = True
        self.register_buffer("global_query_mask", mask, persistent=False)
        self.object_motion = motion_options
        if motion_options["center_conditioning"]:
            # Do not advance the common initialization stream, including GMFlow
            # modules constructed after this parent constructor.
            with torch.random.fork_rng(devices=[]):
                self.center_projection = nn.Linear(3, dim)
            with torch.no_grad():
                self.center_projection.weight.zero_()
                self.center_projection.bias.zero_()
        if motion_options.get("geometry_conditioning", "none") != "none":
            # Both ablation arms have exactly the same parameters and initial
            # function; only the geometry input differs. Preserve common RNG.
            with torch.random.fork_rng(devices=[]):
                self.geometry_projection = nn.Linear(9, dim, bias=False)
            with torch.no_grad():
                self.geometry_projection.weight.zero_()

        if motion_options.get("roi_conditioning", "none") != "none":
            # Read ordered 3x3 native DA3 features in both frames. Only the new
            # final projection is trainable; initialization preserves shared RNG.
            with torch.random.fork_rng(devices=[]):
                self.roi_projection = nn.Linear(
                    2 * 9 * self.image_projection.in_features, dim, bias=False
                )
            nn.init.zeros_(self.roi_projection.weight)

    def pool_tokens(self, state, group):
        tokens = state[:, getattr(self, group + "_slice")]
        if self.pairwise_readout == "mean":
            return tokens.mean(1)
        return getattr(self, group + "_pool")(tokens)
