"""Pack large contiguous saved activations tilewise without changing forward values."""
import torch
from torch.autograd.graph import saved_tensors_hooks
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=['n'])
def _pack(x,out,scales,n,B:tl.constexpr):
    r=tl.program_id(0)*B+tl.arange(0,B)
    v=tl.load(x+r,r<n,other=0.).to(tl.float32)
    scale=tl.maximum(tl.max(tl.abs(v),0)/127.,1e-30)
    tl.store(out+r,libdevice.rint(v/scale).to(tl.int8),r<n)
    tl.store(scales+tl.program_id(0),scale)


@triton.jit(do_not_specialize=['n'])
def _unpack(x,scales,out,n,B:tl.constexpr):
    r=tl.program_id(0)*B+tl.arange(0,B)
    v=tl.load(x+r,r<n,other=0.).to(tl.float32)*tl.load(scales+tl.program_id(0))
    tl.store(out+r,v,r<n)


def _compress(t):
    if (not t.is_cuda or not t.is_contiguous() or t.numel()<4*1024**2
            or t.dtype not in (torch.float32,torch.float16,torch.bfloat16)):
        return t.detach()
    n=t.numel();count=triton.cdiv(n,256)
    data=torch.empty_like(t,dtype=torch.int8)
    scales=torch.empty(count,device=t.device,dtype=torch.float32)
    _pack[(count,)](t,data,scales,n,256,num_warps=4)
    return data,scales,t.dtype


def _restore(value):
    if torch.is_tensor(value):
        return value
    data,scales,dtype=value
    out=torch.empty_like(data,dtype=dtype)
    _unpack[(len(scales),)](data,scales,out,data.numel(),256,num_warps=4)
    return out


def packed_saved_activations():
    return saved_tensors_hooks(_compress,_restore)
