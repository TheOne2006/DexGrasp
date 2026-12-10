"""Unpack fixed input occupancies for the constant-feature 5x5x5 convolution."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n"])
def _unpack(src,dst,n,rows:tl.constexpr):
    r=tl.program_id(0)*rows+tl.arange(0,rows)
    k=tl.arange(0,128)
    packed=tl.load(src+r[:,None]*16+k[None,:]//8,r[:,None]<n,other=0)
    bit=(packed>>(k[None,:]%8))&1
    tl.store(dst+r[:,None]*128+k[None,:],bit.to(tl.float16),r[:,None]<n)


def unpack_stencil(packed):
    n=packed.shape[0]
    out=torch.empty((n,128),device=packed.device,dtype=torch.float16)
    _unpack[(triton.cdiv(n,64),)](packed,out,n,64)
    return out
