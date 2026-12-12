"""Fixed-shape Floating Tiny FM evaluation, including the pose-only likelihood VJP."""
from dataclasses import replace

import torch

from ..models.shared.conditioning import direction_geometry, time_embedding


class _FrozenBias(torch.autograd.Function):
    """Reuse a middle block's forward bias and propagate each use's pose VJP."""
    @staticmethod
    def forward(ctx, geometry, value, preactivation, first_weight, last_weight):
        ctx.save_for_backward(preactivation, first_weight, last_weight)
        ctx.input_dtype = geometry.dtype
        return value

    @staticmethod
    def backward(ctx, dy):
        z, w1, w2 = ctx.saved_tensors
        with torch.autocast(device_type=dy.device.type, enabled=False):
            da = (dy.reshape(-1, w2.shape[0]) @ w2).view_as(z)
            dz = torch.ops.aten.silu_backward.default(da, z)
            dx = (dz.reshape(-1, w1.shape[0]) @ w1).reshape(*z.shape[:-1], 2)
        return dx.to(ctx.input_dtype), None, None, None, None


class FloatingTinyFlow:
    """Own a frozen A1 evaluation model and its fixed-batch pose-VJP graph.

    The dense layers are converted in place to their BF16 evaluation weights.
    Construct this once per checkpoint after the dedicated model is loaded.
    """

    def __init__(self, model, *, graph=True, fuse_pointwise=False):
        cfg = model.cfg
        if (model.training or any(p.requires_grad for p in model.parameters())
                or model.method != 'fm' or cfg.state_shape != (3, 21, 3)
                or cfg.use_scene or cfg.geometry_source != 'grasp' or cfg.geometry_bias_scale != 1
                or any(not (c.adaln and c.depth and c.geometry_bias) or c.direction_adaln
                       for c in cfg.block_conditions)
                or cfg.self_attention_backend != 'centered_fp32' or not cfg.repeat_middle_pair):
            raise ValueError('Floating Tiny requires a frozen three-frame floating A1 FM model')
        self.model = model
        self.use_graph = graph
        self.fuse_pointwise = fuse_pointwise
        self.graph = None
        # These linears run under BF16 autocast on every evaluation. Freeze their
        # casts once, preserving FP32 embeddings, norms, residuals and encoder.
        for module in (model.blocks, model.embed, model.time, model.head, model.gap):
            for layer in module.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.to(torch.bfloat16)

    def _field(self, state, time, context):
        m = self.model
        t = m.time(time_embedding(time))
        x = (m.embed(state) + m.ids.weight[None] + m.stage_ids.weight[:, None, :]).flatten(1, 2)
        geo = direction_geometry(state[:, 1], context.centers[0], context.direction)
        prepared = {}
        for i in m.cfg.block_order:
            block = m.blocks[i]
            if i not in prepared:
                cond = context.gap_embedding + t if block.conditions.depth else t
                mods = [net(cond).chunk(3, -1) for net in block.modulations]
                bias = None
                if i in m.repeated_indices:
                    net = block.biases[0]
                    with torch.no_grad():
                        z = net[0](geo)
                        value = net[2](net[1](z))
                    bias = (value, z, net[0].weight, net[2].weight)
                prepared[i] = mods, bias
            mods, bias = prepared[i]

            def modulate(hidden, index):
                gamma, beta, gate = mods[index]
                norm = block.norms[index](hidden)
                if self.fuse_pointwise:
                    from ._frozen_affine import Affine
                    u = Affine.apply(norm, gamma, beta)
                else:
                    u = (1 + gamma[:, None]) * norm + beta[:, None]
                return u, gate[:, None]

            def residual(hidden, gate, update):
                if self.fuse_pointwise:
                    from ._frozen_affine import GatedResidual
                    return GatedResidual.apply(hidden, gate, update)
                return hidden + gate * update

            u, gate = modulate(x, 0)
            x = residual(x, gate, block.self_attention(u, u))
            u, gate = modulate(x, 1)
            if bias is None:
                # Keep the separate backward contributions at the original BF16 casts.
                bias = block.attention_bias(0, (geo,), context.direction_visible)
            else:
                value = _FrozenBias.apply(geo, *bias)
                if context.direction_visible is not None:
                    value = value * context.direction_visible[:, None, None, None]
                bias = value.permute(0, 3, 1, 2).repeat(1, 1, block.bias_repeats, 1)
            x = residual(x, gate, block.cross[0](u, None, bias, context.kv[i][0]))
            u, gate = modulate(x, 2)
            x = residual(x, gate, block.ffn(u))
        return m.readout(x).float()

    def _step(self, x, t, probe, change, context, steps):
        with torch.enable_grad():
            state = x.detach().requires_grad_(True)
            velocity = self._field(state, t, context)
            vjp, = torch.autograd.grad(velocity, state, grad_outputs=probe)
        with torch.no_grad():
            change.sub_((probe * vjp).flatten(1).sum(1) / steps)
            x.copy_(state + velocity / steps)

    @staticmethod
    def _inputs(context):
        # Tokens have already been projected into K/V by the object encoder.
        visibility = () if context.direction_visible is None else (context.direction_visible,)
        return (context.centers[0], context.direction, context.gap_embedding, *visibility,
                *(x for block in context.kv for x in block[0]))

    def integrate(self, context, initial, probe, steps=20):
        if (steps != 20 or initial.shape != probe.shape or initial.dtype != torch.float32
                or probe.dtype != torch.float32 or initial.device != probe.device):
            raise ValueError('expected the 20-step Tiny noise and matching probe')
        if (not torch.is_autocast_enabled(initial.device.type)
                or torch.get_autocast_dtype(initial.device.type) != torch.bfloat16):
            raise ValueError('Floating Tiny uses BF16 autocast with FP32 integration')
        if (context.kv is None or context.direction is None
                or initial.shape != (len(context.direction), *self.model.cfg.state_shape)):
            raise ValueError('Tiny needs cached K/V and one condition per candidate')
        if self.use_graph and not initial.is_cuda:
            raise ValueError('CUDA graph replay requires CUDA pose tensors')
        if context.direction_visible is not None:
            if context.direction_visible.dtype != torch.bool or context.direction_visible.shape != (len(initial),):
                raise ValueError('invalid per-candidate direction mask')
        if context.direction_embedding is not None:
            raise ValueError('unexpected optional direction conditioning')
        prior = -0.5 * initial.flatten(1).square().sum(1)
        if not self.use_graph:
            x = initial.clone()
            change = torch.zeros_like(prior)
            for step in range(steps):
                self._step(x, x.new_full((len(x),), step / steps), probe, change, context, steps)
            return x, prior, change

        if self.graph is None:
            # Capture private storage: later copies must not mutate an encoded
            # condition that the caller might reuse in another sampling pass.
            self.context = replace(context, tokens=(), centers=(context.centers[0].clone(),),
                                   direction=context.direction.clone(), gap_embedding=context.gap_embedding.clone(),
                                   direction_visible=(None if context.direction_visible is None
                                                      else context.direction_visible.clone()),
                                   kv=tuple(tuple(tuple(x.clone() for x in pair) for pair in block)
                                            for block in context.kv))
            self.x = initial.clone()
            self.probe = probe.clone()
            self.time = prior.new_zeros(len(prior))
            self.change = torch.zeros_like(prior)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._step(self.x, self.time, self.probe, self.change, context, steps)
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._step(self.x, self.time, self.probe, self.change, self.context, steps)
        else:
            if (self.context.direction_visible is None) != (context.direction_visible is None):
                raise ValueError('Tiny CUDA graph direction mask layout changed')
            for dst, src in zip(self._inputs(self.context), self._inputs(context), strict=True):
                if dst.shape != src.shape:
                    raise ValueError('Tiny CUDA graph input shape changed')
                dst.copy_(src)
        self.x.copy_(initial)
        self.probe.copy_(probe)
        self.change.zero_()
        for step in range(steps):
            self.time.fill_(step / steps)
            self.graph.replay()
        return self.x.clone(), prior, self.change.clone()
