import torch
from torch import nn


class StateBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim, heads, dropout = cfg["hidden_dim"], cfg["num_heads"], cfg["dropout"]
        self.cross_attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.self_attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, cfg["ffn_dim"]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(cfg["ffn_dim"], dim),
        )
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, state, image, bias):
        update = self.cross_attention(
            self.norm1(state), image, image, attn_mask=bias, need_weights=False
        )[0]
        state = state + self.dropout1(update)
        normalized = self.norm2(state)
        update = self.self_attention(normalized, normalized, normalized, need_weights=False)[0]
        state = state + self.dropout2(update)
        return state + self.dropout3(self.ffn(self.norm3(state)))


class Dynamic(nn.Module):
    def __init__(
        self,
        cfg,
        *,
        camera_head_input_norm="none",
        camera_head_activation="relu",
        object_head_input_norm="none",
        object_head_activation="relu",
        input_feature_dim=None,
        temporal=None,
    ):
        super().__init__()
        if camera_head_input_norm not in ("none", "layernorm"):
            raise ValueError("Invalid camera head input normalization")
        if object_head_input_norm not in (
            "none",
            "layernorm",
        ) or object_head_activation not in (
            "relu",
            "gelu",
            "leaky_relu",
            "identity",
        ):
            raise ValueError(
                "Object head requires input_norm none/layernorm and activation relu/gelu/leaky_relu/identity"
            )
        if camera_head_activation not in ("relu", "gelu", "leaky_relu", "identity"):
            raise ValueError("Invalid camera head activation")
        self.camera_head_activation = camera_head_activation
        self.object_head_activation = object_head_activation
        dynamic = cfg["model"]["dynamic"]
        self.temporal = temporal
        self.architecture = self.temporal["architecture"]
        self.cfg = dynamic
        self.epsilon = cfg["numerics"]["epsilon"]
        dim = dynamic["hidden_dim"]
        register, camera, objects = (
            dynamic[key] for key in ("register_tokens", "camera_tokens", "object_tokens")
        )
        self.camera_slice = slice(register, register + camera)
        self.object_slice = slice(register + camera, register + camera + objects)
        self.initial_state = nn.Embedding(register + camera + objects, dim)
        # Native backbone remains concat2048; an adapter may select a smaller inlet.
        feature_dim = (
            cfg["model"]["backbone"]["native_contract"]["feature_dim"]
            if input_feature_dim is None
            else input_feature_dim
        )
        if type(feature_dim) is not int or feature_dim <= 0:
            raise ValueError("input_feature_dim must be a positive integer")
        self.image_projection = nn.Linear(feature_dim, dim)
        self.box_embedding = nn.Linear(4, dim)
        self.blocks = nn.ModuleList([StateBlock(dynamic) for _ in range(dynamic["num_layers"])])
        self.camera_head_norm = (
            nn.LayerNorm(dim) if camera_head_input_norm == "layernorm" else nn.Identity()
        )
        self.camera_head = nn.Sequential(
            nn.Linear(dim, dynamic["motion_head_hidden_dim"]),
            {
                "relu": nn.ReLU,
                "gelu": nn.GELU,
                "leaky_relu": nn.LeakyReLU,
                "identity": nn.Identity,
            }[camera_head_activation](),
            nn.Linear(dynamic["motion_head_hidden_dim"], 9),
        )
        # Optional readout-only ablation; recurrent state and legacy head keys stay unchanged.
        self.object_head_norm = (
            nn.LayerNorm(dim) if object_head_input_norm == "layernorm" else nn.Identity()
        )
        self.object_head = nn.Sequential(
            nn.Linear(dim, dynamic["motion_head_hidden_dim"]),
            {
                "relu": nn.ReLU,
                "gelu": nn.GELU,
                "leaky_relu": nn.LeakyReLU,
                "identity": nn.Identity,
            }[object_head_activation](),
            nn.Linear(dynamic["motion_head_hidden_dim"], 9),
        )

    def attention_bias(self, boxes, grid, valid):
        """Finite additive soft preferences [B,20,N]; padding alone gets -inf."""
        points = grid.flatten(0, 1)[None]
        lower, upper = boxes[:, None, :2], boxes[:, None, 2:]
        inside = ((points >= lower) & (points <= upper)).all(-1)
        margin = (upper - lower) * self.cfg["attention_bias"]["object_context_margin"]
        if not torch.isfinite(margin).all():
            raise ValueError(
                "model.dynamic.attention_bias.object_context_margin overflows FP32 coordinates"
            )
        context = ((points >= lower - margin) & (points <= upper + margin)).all(-1)
        bias = torch.zeros(
            (boxes.shape[0], self.initial_state.num_embeddings, points.shape[1]),
            device=boxes.device,
        )
        bias[:, self.camera_slice] = (
            -self.cfg["attention_bias"]["camera_object_penalty"] * inside[:, None].float()
        )
        bias[:, self.object_slice] = (
            -self.cfg["attention_bias"]["object_outside_penalty"] * (~context[:, None]).float()
        )
        return bias.masked_fill(~valid.flatten(1)[:, None], -torch.inf)
