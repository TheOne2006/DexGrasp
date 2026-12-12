"""Tensor-scaled FP8 with fused dual-layout conversion and a GEMM bias epilogue."""
import torch
import triton
import triton.language as tl


@triton.jit
def _quant(X,R,T,M:tl.constexpr,K:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,
           GAIN:tl.constexpr, GRAD:tl.constexpr,BR:tl.constexpr,BC:tl.constexpr):
    i=tl.program_id(0)*BR+tl.arange(0,BR)
    j=tl.program_id(1)*BC+tl.arange(0,BC)
    v=tl.load(X+i[:,None]*S0+j[None,:]*S1,(i[:,None]<M)&(j[None,:]<K),other=0.).to(tl.float32)*GAIN
    if GRAD:
        q=tl.minimum(tl.maximum(v,-57344.),57344.).to(tl.float8e5)
    else:
        q=tl.minimum(tl.maximum(v,-448.),448.).to(tl.float8e4nv)
    q=q.to(tl.uint8,bitcast=True)
    tl.store(R+i[:,None]*K+j[None,:],q,(i[:,None]<M)&(j[None,:]<K))
    tl.store(T+j[:,None]*M+i[None,:],tl.trans(q),(j[:,None]<K)&(i[None,:]<M))


def _buffers(x):
    m,k=x.shape
    return x.new_empty((m,k),dtype=torch.uint8),x.new_empty((k,m),dtype=torch.uint8)


@torch.library.custom_op('dexgrasp::fp8_dual_layout',mutates_args=())
def _pack(x:torch.Tensor,gain:int,grad:bool)->tuple[torch.Tensor,torch.Tensor]:
    r,t=_buffers(x)
    m,k=x.shape
    _quant[(triton.cdiv(m,32),triton.cdiv(k,64))](x,r,t,m,k,*x.stride(),gain,grad,32,64,num_warps=4)
    return r,t


@_pack.register_fake
def _fake(x,gain,grad):
    return _buffers(x)


def _mm(a,b,sa,sb,grad=False,bias=None,fast=True):
    dtype=torch.float8_e5m2 if grad else torch.float8_e4m3fn
    return torch._scaled_mm(a.view(dtype),b.view(torch.float8_e4m3fn).T,
                            scale_a=sa,scale_b=sb,bias=bias,out_dtype=torch.bfloat16,use_fast_accum=fast)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,b):
        a,at=_pack(x.reshape(-1,x.shape[-1]),4,False)
        weight,wt=_pack(w,256,False)
        sa=x.new_full((1,),1/4,dtype=torch.float32)
        sw=x.new_full((1,),1/256,dtype=torch.float32)
        sg=x.new_full((1,),1/1024,dtype=torch.float32)
        ctx.save_for_backward(at,wt,sa,sw,sg)
        ctx.shape=x.shape
        return _mm(a,weight,sa,sw,bias=b).reshape(*x.shape[:-1],w.shape[0])

    @staticmethod
    def backward(ctx,dy):
        at,wt,sa,sw,sg=ctx.saved_tensors
        g=dy.reshape(-1,dy.shape[-1])
        q,qt=_pack(g,1024,True)
        dx=_mm(q,wt,sg,sw,grad=True).reshape(ctx.shape)
        dw=_mm(qt,at,sg,sa,grad=True,fast=False)
        return dx,dw,g.sum(0,dtype=torch.float32)


def linear(x,w,b):
    return _Linear.apply(x.bfloat16(),w.bfloat16(),b.bfloat16())
