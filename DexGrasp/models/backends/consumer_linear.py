"""FP16 forward and input gradients, BF16/FP32-accumulated long weight reductions."""
import torch


class _ConsumerLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b):
        with torch.autocast('cuda', enabled=False):
            a = x.reshape(-1,x.shape[-1]).half()
            weight = w.half()
            y = torch.addmm(b.half(), a, weight.T)
        ctx.save_for_backward(a,weight)
        ctx.shape = x.shape
        ctx.input_type = x.dtype
        return y.view(*x.shape[:-1],weight.shape[0]).bfloat16()

    @staticmethod
    def backward(ctx, grad):
        a,w = ctx.saved_tensors
        with torch.autocast('cuda', enabled=False):
            g = grad.reshape(-1,grad.shape[-1]).contiguous()
            dx = (g.half() @ w).view(ctx.shape).to(ctx.input_type)
            # Weight gradient contracts over batch x tokens, up to 153,600 here.
            # BF16 matmul preserves FP32 accumulation for this long reduction.
            dw = g.bfloat16().T @ a.bfloat16()
            db = g.sum(0, dtype=torch.float32)
        return dx,dw,db


def linear(x, weight, bias):
    return _ConsumerLinear.apply(x,weight,bias)
