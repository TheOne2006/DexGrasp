"""Pointwise kernels for a frozen AdaLN block inside the pose likelihood VJP."""
import torch
import triton
import triton.language as tl


@triton.jit
def _apply(X, G, Y, OUT, n: tl.constexpr, tokens: tl.constexpr, width: tl.constexpr,
           op: tl.constexpr, tile: tl.constexpr):
    idx = tl.program_id(0) * tile + tl.arange(0, tile)
    mask = idx < n
    cond = idx // (tokens*width) * width + idx % width
    x = tl.load(X + idx, mask=mask, other=0)
    g = tl.load(G + cond, mask=mask, other=0)
    if op == 0:
        # Eager rounds 1 + gamma to BF16 before multiplying the FP32 norm.
        beta = tl.load(Y + cond, mask=mask, other=0)
        scale = (1. + g.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        z = tl.inline_asm_elementwise(
            "{ .reg .f32 product; mul.rn.f32 product, $1, $2; add.rn.f32 $0, product, $3; }",
            constraints="=f,f,f,f",args=[x.to(tl.float32),scale,beta.to(tl.float32)],
            dtype=tl.float32,is_pure=True,pack=1)
    elif op == 1:
        scale = (1. + g.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        z = x.to(tl.float32) * scale
    elif op == 2:
        update = tl.load(Y + idx, mask=mask, other=0)
        product = (g.to(tl.float32) * update.to(tl.float32)).to(tl.bfloat16)
        z = x.to(tl.float32) + product.to(tl.float32)
    else:
        z = x.to(tl.bfloat16).to(tl.float32) * g.to(tl.float32)
    tl.store(OUT + idx, z, mask=mask)


def _launch(x, g, y, dtype, op):
    out = torch.empty(x.shape, device=x.device, dtype=dtype)
    _apply[(triton.cdiv(x.numel(), 1024),)](x.contiguous(), g, y, out, x.numel(),
                                             x.shape[1], x.shape[2], op, 1024,
                                             enable_fp_fusion=False)
    return out


class Affine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, norm, gamma, beta):
        gamma, beta = gamma.contiguous(), beta.contiguous()
        ctx.save_for_backward(gamma)
        return _launch(norm, gamma, beta, norm.dtype, 0)

    @staticmethod
    def backward(ctx, dy):
        gamma, = ctx.saved_tensors
        return _launch(dy, gamma, gamma, torch.float32, 1), None, None


class GatedResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, update):
        gate = gate.contiguous()
        ctx.save_for_backward(gate)
        return _launch(x, gate, update.contiguous(), x.dtype, 2)

    @staticmethod
    def backward(ctx, dy):
        gate, = ctx.saved_tensors
        return dy, None, _launch(dy, gate, gate, torch.bfloat16, 3)
