"""Python mirror of the C++ AzNet (src/az_network.cpp), for profiling and compilation.

Parameter names match the C++ module, so a C++ checkpoint loads directly:

    net = load_checkpoint("models/4p/checkpoint.pt")
    logits, value_logits, vp = net(observations)   # observations [B, 2977] float

Keep this file in step with AzNetImpl; tools/az_compile.py checks the two agree
on real positions (dumped with `catan_agent az-dump`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import checkpoint

# Observation layout (GameState::k*), see include/catan/game.hpp.
HEXES, VERTICES, EDGES, PLAYERS = 19, 54, 72, 4
HEX_F, VERTEX_F, PLAYER_F, GLOBAL_F = 22, 43, 43, 65
HEX_OFF = 0
VERTEX_OFF = HEX_OFF + HEXES * HEX_F
PLAYER_OFF = VERTEX_OFF + VERTICES * VERTEX_F
GLOBAL_OFF = PLAYER_OFF + PLAYERS * PLAYER_F
OBS = GLOBAL_OFF + GLOBAL_F
SEATS = 4
NUM_ACTIONS = 326
OTHER_ACTIONS = NUM_ACTIONS - (54 * 2 + 72 + 19)
TOKENS = 1 + HEXES + VERTICES + PLAYERS + 1
HEX_TOKEN, VERTEX_TOKEN = 1, 1 + HEXES


class AzNet(nn.Module):
    def __init__(self, width=128, layers=4, heads=4, ff_multiplier=4, head_hidden=256, relations=12):
        super().__init__()
        w = width
        self.width, self.heads, self.layers = width, heads, layers
        self.encode_hex = nn.Linear(HEX_F, w)
        self.encode_vertex = nn.Linear(VERTEX_F, w)
        self.encode_player = nn.Linear(PLAYER_F, w)
        self.encode_global = nn.Linear(GLOBAL_F, w)
        self.token_identity = nn.Parameter(torch.zeros(1, TOKENS, w))
        self.summary_token = nn.Parameter(torch.zeros(1, 1, w))
        self.relation_bias = nn.Parameter(torch.zeros(relations, heads))
        self.register_buffer("relation", torch.zeros(TOKENS, TOKENS, dtype=torch.long))
        self.register_buffer("edge_ends", torch.zeros(EDGES * 2, dtype=torch.long))
        self.edge_embed = nn.Parameter(torch.zeros(EDGES, w))
        self.input_norm = nn.LayerNorm(w)
        self.output_norm = nn.LayerNorm(w)
        for i in range(layers):
            setattr(self, f"block{i}_attention_norm", nn.LayerNorm(w))
            setattr(self, f"block{i}_feedforward_norm", nn.LayerNorm(w))
            setattr(self, f"block{i}_qkv", nn.Linear(w, 3 * w))
            setattr(self, f"block{i}_projection", nn.Linear(w, w))
            setattr(self, f"block{i}_expand", nn.Linear(w, ff_multiplier * w))
            setattr(self, f"block{i}_contract", nn.Linear(ff_multiplier * w, w))
        for name, out in (("vertex", 2), ("edge", 1), ("hex", 1)):
            setattr(self, f"{name}_in", nn.Linear(w, w))
            setattr(self, f"{name}_ctx", nn.Linear(w, w))
            setattr(self, f"{name}_out", nn.Linear(w, out))
        mlp = lambda out: nn.Sequential(nn.Linear(w, head_hidden), nn.GELU(), nn.Linear(head_hidden, out))
        self.other = mlp(OTHER_ACTIONS)
        self.value = mlp(SEATS)
        self.vp = mlp(SEATS)
        # Roll head: win logits per seat after each dice sum, from the hex tokens
        # carrying that number plus the summary (only computed with roll=True).
        self.roll_in = nn.Linear(w, w)
        self.roll_ctx = nn.Linear(w, w)
        self.roll_out = nn.Linear(w, SEATS)
        self.roll_seven = nn.Parameter(torch.zeros(1, 1, w))
        # Value and VP also read a pooled view of every other token; the branch
        # starts at zero output (checkpoints from before it keep their value).
        self.pool_in = nn.Linear(w, w)
        self.pool_ctx = nn.Linear(w, w)
        self.pool_mix = nn.Linear((PLAYERS + 3) * w, head_hidden)
        self.pool_value = nn.Linear(head_hidden, SEATS)
        self.pool_vp = nn.Linear(head_hidden, SEATS)
        for layer in (self.pool_value, self.pool_vp):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, obs, roll=False):
        b = obs.shape[0]
        w, heads = self.width, self.heads

        def piece(offset, count, width):
            return obs[:, offset:offset + count * width].reshape(b, count, width)

        tokens = torch.cat([
            self.summary_token.expand(b, 1, w).to(obs.dtype),
            self.encode_hex(piece(HEX_OFF, HEXES, HEX_F)),
            self.encode_vertex(piece(VERTEX_OFF, VERTICES, VERTEX_F)),
            self.encode_player(piece(PLAYER_OFF, PLAYERS, PLAYER_F)),
            self.encode_global(piece(GLOBAL_OFF, 1, GLOBAL_F)),
        ], 1)
        x = self.input_norm(tokens + self.token_identity)
        bias = self.relation_bias[self.relation.view(-1)].view(TOKENS, TOKENS, heads).permute(2, 0, 1)
        bias = bias.unsqueeze(0).contiguous()
        for i in range(self.layers):
            h = getattr(self, f"block{i}_qkv")(getattr(self, f"block{i}_attention_norm")(x))
            q, k, v = (t.view(b, TOKENS, heads, w // heads).transpose(1, 2) for t in h.chunk(3, -1))
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
            x = x + getattr(self, f"block{i}_projection")(a.transpose(1, 2).reshape(b, TOKENS, w))
            x = x + getattr(self, f"block{i}_contract")(
                F.gelu(getattr(self, f"block{i}_expand")(getattr(self, f"block{i}_feedforward_norm")(x))))
        x = self.output_norm(x)
        summary = x[:, 0]

        def head(name, offset, count):
            items = x[:, offset:offset + count]
            inner = getattr(self, f"{name}_in")(items) + getattr(self, f"{name}_ctx")(summary).unsqueeze(1)
            return getattr(self, f"{name}_out")(F.gelu(inner))

        vertex = head("vertex", VERTEX_TOKEN, VERTICES)
        ends = x.index_select(1, self.edge_ends).view(b, EDGES, 2, w).sum(2)
        edge = self.edge_out(F.gelu(self.edge_in(ends) + self.edge_embed.to(ends.dtype)
                                    + self.edge_ctx(summary).unsqueeze(1))).squeeze(-1)
        hexes = head("hex", HEX_TOKEN, HEXES).squeeze(-1)
        logits = torch.cat([vertex[:, :, 0], vertex[:, :, 1], edge, hexes, self.other(summary)], 1).float()
        players = obs[:, GLOBAL_OFF + 12:GLOBAL_OFF + 15].argmax(1) + 2
        absent = torch.arange(SEATS, device=obs.device).unsqueeze(0) >= players.unsqueeze(1)
        read = F.gelu(self.pool_in(x[:, HEX_TOKEN:]) + self.pool_ctx(summary).unsqueeze(1))
        pooled = F.gelu(self.pool_mix(torch.cat([
            read[:, :HEXES].mean(1), read[:, HEXES:HEXES + VERTICES].mean(1),
            read[:, HEXES + VERTICES:].reshape(b, (PLAYERS + 1) * w)], 1)))
        value_logits = (self.value(summary) + self.pool_value(pooled)).float().masked_fill(absent, -1e9)
        vp = (self.vp(summary) + self.pool_vp(pooled)).float()
        if roll:
            hex_tokens = x[:, HEX_TOKEN:HEX_TOKEN + HEXES]
            numbers = piece(HEX_OFF, HEXES, HEX_F)[:, :, 6:16].transpose(1, 2).to(hex_tokens.dtype)
            pooled = torch.bmm(numbers, hex_tokens)
            by_sum = torch.cat([pooled[:, :5], self.roll_seven.expand(b, 1, w).to(hex_tokens.dtype), pooled[:, 5:]], 1)
            rolls = self.roll_out(F.gelu(self.roll_in(by_sum) + self.roll_ctx(summary).unsqueeze(1)))
            return logits, value_logits, vp, rolls.reshape(b, 11 * SEATS).float()
        return logits, value_logits, vp


def load_checkpoint(path, device="cpu"):
    """A C++ AzNet checkpoint (path and path.json) as a Python AzNet."""
    meta = json.loads(Path(str(path) + ".json").read_text())
    shape = meta["network"]
    net = AzNet(shape["width"], shape["layers"], shape["heads"], shape.get("ffMultiplier", 4),
                shape["headHidden"])
    state = {k: torch.from_numpy(v) for k, v in checkpoint.read_tensors(path).items()}
    # Training-only heads; "roll." is the first roll head (an MLP on the summary), since replaced.
    state = {k: v for k, v in state.items()
             if not k.startswith("hidden.") and not k.startswith("roll.") and not k.startswith("future_")}
    missing, unexpected = net.load_state_dict(state, strict=False)
    # Checkpoints from before the roll head lack it (it keeps its initial weights).
    missing = [k for k in missing if not k.startswith("roll") and not k.startswith("pool")]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing {missing}, unexpected {unexpected}")
    return net.to(device).eval()
