"""Write the rounded FFN preactivation gradient and reduce its magnitude in one pass."""
import torch
import triton
import triton.language as tl


@triton.jit
def _dz_amax(DH, DERIV, INV, DZ, PEAK, M: tl.constexpr, N: tl.constexpr,
             H0: tl.constexpr, H1: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr,
             TILE: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    valid = i < M * N
    row, col = i // N, i % N
    h = tl.load(DH + row * H0 + col * H1, valid, 0.).to(tl.float32)
    code = tl.load(DERIV + row * D0 + col * D1, valid, 0).to(tl.float32)
    factor = tl.load(INV) * 0.015625
    d = (h * tl.fma(code, 1. / 192., -0.14) * factor).to(tl.bfloat16)
    tl.store(DZ + i, d, valid)
    # The positive BF16 bit pattern is monotone, with NaNs ordered above infinity.
    # Reduce the stored (rounded) value so the next gain sees the same maximum.
    magnitude = d.to(tl.uint16, bitcast=True).to(tl.int32) & 0x7fff
    maximum = tl.max(tl.where(valid, magnitude, 0), axis=0)
    tl.store(PEAK + tl.program_id(0), maximum.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32))


_TILE = 2048


@torch.library.custom_op('dexgrasp::gelu_grad_amax', mutates_args=())
def gelu_grad_amax(dh: torch.Tensor, derivative: torch.Tensor, inv_gain: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = dh.shape
    dz = dh.new_empty((m, n))
    partial = dh.new_empty((triton.cdiv(m * n, _TILE),), dtype=torch.float32)
    _dz_amax[(partial.numel(),)](dh, derivative, inv_gain, dz, partial, m, n,
                                *dh.stride(), *derivative.stride(), _TILE, num_warps=4)
    return dz, partial


@gelu_grad_amax.register_fake
def _fake(dh, derivative, inv_gain):
    return dh.new_empty(dh.shape), dh.new_empty((triton.cdiv(dh.numel(), _TILE),), dtype=torch.float32)
