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
        self.exclusive = exclusive
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, width)

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def project_kv(self, tokens):
        k, v = self.key_value(tokens).chunk(2, -1)
        return self.split(k), self.split(v)

    def forward(self, query, tokens=None, bias=None, kv=None):
        q = self.split(self.query(query))
        k, v = self.project_kv(tokens) if kv is None else kv
        if bias is not None:
            bias = bias.to(q.dtype)
        # PyTorch chooses a supported SDPA kernel; additive per-head bias stays differentiable.
        if self.backend == 'centered_fp32':
            if bias is not None:
                raise ValueError('centered_fp32 is for unbiased self-attention')
            value = centered_attention(q, k, v)
        else:
            value = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0)
        if self.exclusive:
            # Project each hand token's head output off its own value direction (Looped-DiT, eq. 6).
            unit = F.normalize(v.float(), dim=-1, eps=1e-6)
            output = value.float()
            value = (output - (output * unit).sum(-1, keepdim=True) * unit).to(value.dtype)
        return self.output(value.transpose(1, 2).flatten(2))
