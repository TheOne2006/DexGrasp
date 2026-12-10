"""Tensor-scaled FP8 for large feed-forward matrices, with FP32 master weights."""
import torch
from torch.nn import functional as F


def _quantize(t):
    # E4M3FN supports finite magnitudes through 448. Scale in FP32 and retain
    # one device-resident scalar per operand so no host synchronization occurs.
    scale = t.detach().abs().amax().float().clamp_min(1e-12) / 448.
    return (t.float()/scale).clamp(-448.,448.).to(torch.float8_e4m3fn),scale.reshape(1)


def _matmul(a, sa, bt, sb):
    return torch._scaled_mm(a.contiguous(),bt.contiguous().T,
                            scale_a=sa,scale_b=sb,out_dtype=torch.bfloat16,
                            use_fast_accum=False)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,bias):
        a,sa=_quantize(x.reshape(-1,x.shape[-1]))
        w,sw=_quantize(weight)
        ctx.save_for_backward(a,sa,w,sw)
        ctx.shape=x.shape
        return (_matmul(a,sa,w,sw)+bias).reshape(*x.shape[:-1],w.shape[0])

    @staticmethod
    def backward(ctx,grad):
        a,sa,w,sw=ctx.saved_tensors
        dy=grad.reshape(-1,grad.shape[-1])
        gy,sg=_quantize(dy)
        dx=_matmul(gy,sg,w.T,sw).reshape(ctx.shape)
        dw=_matmul(gy.T,sg,a.T,sa)
        return dx,dw,dy.sum(0)


def feed_forward(net,x,fp8):
    if not fp8 or not x.is_cuda or not torch.is_autocast_enabled('cuda'):
        return net(x)
    # The third GEMM (dW) contracts over flattened batch x tokens.
    if x.numel()//x.shape[-1] % 16 or x.shape[-1] % 16 or net[0].out_features % 16:
        return net(x)
    first,last=net[0],net[2]
    u=_Linear.apply(x.bfloat16(),first.weight.bfloat16(),first.bias.bfloat16())
    return _Linear.apply(F.gelu(u),last.weight.bfloat16(),last.bias.bfloat16())
