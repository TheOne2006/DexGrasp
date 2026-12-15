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
        self.fused_bias_mlp = False
        self.float8_ffn = False
        self.consumer_linear = False
        self.block_scaled_linear = False
        self.projection_recipe = 'nvfp4'
        self.split_weight_gradient = False
        self.fused_fp4_ffn = False
        self.fused_ffn_grad_amax = False
        self.fp4_forward_only_ffn = False
        self.bf16_ffn = False
        self.checkpoint_ffn = False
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

    def attention_bias(self, i, geometry, direction_visible):
        bias = None
        if self.biases:
            net = self.biases[i]
            if (self.training and self.fused_bias_mlp and net[2].out_features == 8 and geometry[i].is_cuda
                    and torch.get_autocast_dtype('cuda') == torch.bfloat16 and torch.is_autocast_enabled('cuda')):
                from ..backends.bias_mlp import bias_mlp
                value = bias_mlp(geometry[i].contiguous().bfloat16(), net[0].weight.bfloat16(),
                                 net[0].bias.bfloat16(), net[2].weight.bfloat16(), net[2].bias.bfloat16())
            else:
                value = (checkpoint(net, geometry[i], use_reentrant=False, preserve_rng_state=False)
                         if self.checkpoint_direction_bias and self.training and torch.is_grad_enabled()
                         else net(geometry[i]))
            if self.bias_scale != 1.0:
                value = value * self.bias_scale
            if direction_visible is not None:
                value = value * direction_visible[:, None, None, None]
            bias = value.permute(0, 3, 1, 2)
            if self.bias_repeats > 1 and not (self.training and self.cross[i].compact_cross_attention):
                bias = bias.repeat(1, 1, self.bias_repeats, 1)
        return bias

    def forward(self, x, condition, tokens, geometry, kv=None, gap_embedding=None, direction_embedding=None, direction_visible=None, prepared_bias=None, scene_visible=None):
        if self.conditions.depth and gap_embedding is not None:
            condition = gap_embedding + condition
        if self.conditions.direction_adaln and direction_embedding is not None:
            condition = condition + direction_embedding
        if self.modulations is None:
            # Plain pre-LN ablation: keep FM time and any selected depth as additive inputs.
            x = x + condition[:, None]
        u, gate = self.modulate(x, condition, 0)
        x = x + gate * self.self_attention(u, u)
        # An omitted environment skips its residual. FFN modulation keeps its fixed slot.
        for i in range(min(len(self.cross), len(tokens))):
            u, gate = self.modulate(x, condition, i+1)
            if i == 1 and scene_visible is not None:
                gate = gate * scene_visible[:, None, None]
            bias = (prepared_bias[i] if prepared_bias is not None else
                    self.attention_bias(i, geometry, direction_visible))
            memory = self.context_norms[i](tokens[i]) if kv is None else None
            x = x + gate * self.cross[i](u, memory, bias, None if kv is None else kv[i])
        if self.checkpoint_ffn and self.training and torch.is_grad_enabled():
            return checkpoint(self.feed_forward_residual, x, condition, use_reentrant=False, preserve_rng_state=False)
        return self.feed_forward_residual(x, condition)

    def feed_forward_residual(self, x, condition):
        u, gate = self.modulate(x, condition, len(self.cross)+1)
        if self.training and self.bf16_ffn:
            return x + gate * self.ffn(u)
        if self.training and self.fp4_forward_only_ffn and u.is_cuda:
            from ..backends.block_scaled_linear import forward_only_ffn
            return x + gate * forward_only_ffn(self.ffn,u)
        if self.training and self.fused_fp4_ffn and u.is_cuda:
            from ..backends.block_scaled_linear import feed_forward
            return x + gate * feed_forward(self.ffn,u,self.projection_recipe, self.split_weight_gradient, self.fused_ffn_grad_amax)
        if self.training and self.float8_ffn:
            from ..backends.float8_linear import feed_forward
            return x + gate * feed_forward(self.ffn, u, True)
        if self.training and self.block_scaled_linear and u.is_cuda:
            from ..backends.block_scaled_linear import linear
            first, gelu, last = self.ffn
            hidden = linear(u, first.weight, first.bias, self.projection_recipe, self.split_weight_gradient)
            result = linear(gelu(hidden), last.weight, last.bias, self.projection_recipe, self.split_weight_gradient)
            return x + gate * result
        if self.training and self.consumer_linear and u.is_cuda:
            from ..backends.consumer_linear import linear
            first, gelu, last = self.ffn
            result = linear(gelu(linear(u, first.weight, first.bias)), last.weight, last.bias)
            return x + gate * result
        return x + gate * self.ffn(u)


def recompute_block(block, x, time, tokens, geometry, gap, direction, direction_visible=None, kv=None, bias=None, scene_visible=None):
    # Reentrant checkpointing records gradients for top-level tensor arguments.
    # Keep both encoder memories and any differentiable geometry in that list.
    branches = len(tokens)
    geom_end = branches + len(geometry)
    flat_kv = () if kv is None else tuple(value for pair in kv for value in pair)
    kv_end = geom_end + len(flat_kv)
    flat_bias = () if bias is None else bias

    def forward(x, time, gap, direction, *memory):
        pairs = tuple(zip(memory[geom_end:kv_end:2], memory[geom_end+1:kv_end:2])) if kv is not None else None
        return block(x, time, memory[:branches], memory[branches:geom_end], pairs,
                     gap, direction, direction_visible, memory[kv_end:] if bias is not None else None, scene_visible)

    return checkpoint(forward, x, time, gap, direction, *tokens, *geometry, *flat_kv, *flat_bias,
                      use_reentrant=True, preserve_rng_state=False)
