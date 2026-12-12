"""Self- and cross-attention with selectable numerical precision."""
import torch
from torch import nn
from torch.nn import functional as F


def centered_attention(q, k, v):
    """Short self-attention with explicit FP32 probabilities and backward.

    Subtracting the mean key is a softmax-invariant row shift. It removes
    the large common logit offset without normalizing or clipping learned Q/K.
    Keeping probabilities avoids flash backward's reconstruction from FP32 LSE.
    Differentiating through centering also enforces the zero-sum key gradient.
    Callers select IEEE FP32 matmul rather than TF32 for this backend.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        qf, kf, vf = q.to(dtype), k.to(dtype), v.to(dtype)
        kf = kf - kf.mean(dim=-2, keepdim=True)
        logits = (qf * (q.shape[-1] ** -0.5)) @ kf.transpose(-1, -2)
        probabilities = logits.softmax(dim=-1)
        return (probabilities @ vf).to(q.dtype)


class Attention(nn.Module):
    def __init__(self, width, heads, backend='auto', *, exclusive=False):
        super().__init__()
        self.heads = heads
        self.backend = backend
        self.fused_centered_attention = False
        self.pack_self_qkv = False
        self.bf16_packed_qkv = False
        self.consumer_linear = False
        self.block_scaled_linear = False
        self.compact_cross_attention = False
        self.projection_recipe = 'nvfp4'
        self.split_weight_gradient = False
        self.exclusive = exclusive
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, width)

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def project(self, layer, x):
        if self.training and self.block_scaled_linear and x.is_cuda:
            from ..backends.block_scaled_linear import linear
            return linear(x, layer.weight, layer.bias,self.projection_recipe, self.split_weight_gradient)
        if self.training and self.consumer_linear and x.is_cuda:
            from ..backends.consumer_linear import linear
            return linear(x, layer.weight, layer.bias)
        return layer(x)

    def project_kv(self, tokens):
        k, v = self.project(self.key_value, tokens).chunk(2, -1)
        return self.split(k), self.split(v)

    def forward(self, query, tokens=None, bias=None, kv=None):
        if self.training and self.pack_self_qkv and tokens is query and kv is None:
            weights = torch.cat((self.query.weight, self.key_value.weight))
            biases = torch.cat((self.query.bias, self.key_value.bias))
            if self.bf16_packed_qkv:
                projected = F.linear(query, weights, biases)
            elif self.training and self.block_scaled_linear and query.is_cuda:
                from ..backends.block_scaled_linear import linear
                projected = linear(query, weights, biases,self.projection_recipe, self.split_weight_gradient)
            elif self.training and self.consumer_linear and query.is_cuda:
                from ..backends.consumer_linear import linear
                projected = linear(query, weights, biases)
            else:
                projected = F.linear(query, weights, biases)
            q, k, v = (self.split(item) for item in projected.chunk(3, -1))
        else:
            q = self.split(self.project(self.query, query))
            k, v = self.project_kv(tokens) if kv is None else kv
        if bias is not None:
            bias = bias.to(q.dtype)
        # PyTorch chooses a supported SDPA kernel; additive per-head bias stays differentiable.
        if self.backend == 'centered_fp32':
            if bias is not None:
                raise ValueError('centered_fp32 is for unbiased self-attention')
            if (self.training and self.fused_centered_attention and q.is_cuda and q.dtype == torch.bfloat16
                    and 16 <= q.shape[-2] <= 64 and q.shape[-1] == 64):
                from ..backends.short_attention import attention
                value = attention(q, k, v)[0]
            else:
                value = centered_attention(q, k, v)
        elif (self.training and self.compact_cross_attention and bias is not None and
              q.is_cuda and q.dtype == torch.bfloat16 and q.shape[-2:] == (63,64)
              and k.shape[-2:] == (128,64) and bias.shape[-2:] == (21,128)):
            from ..backends.compact_cross import attention
            value = attention(q,k,v,bias)[0]
        else:
            if bias is not None and bias.shape[-2] != q.shape[-2] and bias.shape[-2] != 1:
                bias = bias.repeat(1,1,q.shape[-2]//bias.shape[-2],1)
            value = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0)
        if self.exclusive:
            # Project each hand token's head output off its own value direction (Looped-DiT, eq. 6).
            unit = F.normalize(v.float(), dim=-1, eps=1e-6)
            output = value.float()
            value = (output - (output * unit).sum(-1, keepdim=True) * unit).to(value.dtype)
        return self.project(self.output, value.transpose(1, 2).flatten(2))
