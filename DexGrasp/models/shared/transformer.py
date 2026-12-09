"""Conditioned self-attention, geometry cross-attention, and activation recomputation."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .attention import Attention


class ConditionalBlock(nn.Module):
    def __init__(self, cfg, layer_index=0, *, ffn_ratio=4):
        super().__init__()
        w = cfg.width
        scene_attention = cfg.use_scene and (not cfg.alternate_scene_attention or layer_index % 2 == 1)
        branches = 2 if scene_attention else 1
        self.conditions = cfg.block_conditions[layer_index]
        self.norms = nn.ModuleList(nn.LayerNorm(w) for _ in range(branches+2))
        self.modulations = nn.ModuleList(nn.Sequential(nn.SiLU(), nn.Linear(w, 3*w))
                                         for _ in range(branches+2)) if self.conditions.adaln else None
        self.self_attention = Attention(w, cfg.heads, cfg.self_attention_backend,
                                        exclusive=cfg.loop_xsa and 0 < layer_index < cfg.depth - 1)
        self.cross = nn.ModuleList(Attention(w, cfg.heads) for _ in range(branches))
        self.context_norms = nn.ModuleList(nn.LayerNorm(w) for _ in range(branches))
        self.biases = nn.ModuleList(nn.Sequential(nn.Linear(2, 64), nn.SiLU(),
                                                 nn.Linear(64, cfg.heads))
                                   for _ in range(branches if self.conditions.geometry_bias else 0))
        self.ffn = nn.Sequential(nn.Linear(w, ffn_ratio*w), nn.GELU(), nn.Linear(ffn_ratio*w, w))
        self.checkpoint_direction_bias = False
        self.bias_scale = cfg.geometry_bias_scale
        self.bias_repeats = cfg.stages if cfg.geometry_source == 'grasp' else 1

    def modulate(self, x, condition, i):
        if self.modulations is None:
            return self.norms[i](x), 1.0
        gamma, beta, gate = self.modulations[i](condition).chunk(3, -1)
        u = (1 + gamma[:, None]) * self.norms[i](x) + beta[:, None]
        return u, gate[:, None]

    def prepare_kv(self, tokens):
        return tuple(attn.project_kv(norm(g)) for attn, norm, g in
                     zip(self.cross, self.context_norms, tokens))

    def forward(self, x, condition, tokens, geometry, kv=None, gap_embedding=None, direction_embedding=None, direction_visible=None):
        if self.conditions.depth and gap_embedding is not None:
            condition = gap_embedding + condition
        if self.conditions.direction_adaln and direction_embedding is not None:
            condition = condition + direction_embedding
        if self.modulations is None:
            # Plain pre-LN ablation: keep FM time and any selected depth as additive inputs.
            x = x + condition[:, None]
        u, gate = self.modulate(x, condition, 0)
        x = x + gate * self.self_attention(u, u)
        for i in range(len(self.cross)):
            u, gate = self.modulate(x, condition, i+1)
            bias = None
            if self.biases:
                value = (checkpoint(self.biases[i], geometry[i], use_reentrant=False, preserve_rng_state=False)
                         if self.checkpoint_direction_bias and self.training and torch.is_grad_enabled()
                         else self.biases[i](geometry[i]))
                if self.bias_scale != 1.0:
                    value = value * self.bias_scale
                if direction_visible is not None:
                    value = value * direction_visible[:, None, None, None]
                bias = value.permute(0, 3, 1, 2)
                if self.bias_repeats > 1:
                    bias = bias.repeat(1, 1, self.bias_repeats, 1)
            memory = self.context_norms[i](tokens[i]) if kv is None else None
            x = x + gate * self.cross[i](u, memory, bias, None if kv is None else kv[i])
        u, gate = self.modulate(x, condition, len(self.cross)+1)
        return x + gate * self.ffn(u)


def recompute_block(block, x, time, tokens, geometry, gap, direction, direction_visible=None):
    # Reentrant checkpointing records gradients for top-level tensor arguments.
    # Keep both encoder memories and any differentiable geometry in that list.
    branches = len(tokens)
    def forward(x, time, gap, direction, *memory):
        return block(x, time, memory[:branches], memory[branches:], None, gap, direction, direction_visible)
    return checkpoint(forward, x, time, gap, direction, *tokens, *geometry,
                      use_reentrant=True, preserve_rng_state=False)
