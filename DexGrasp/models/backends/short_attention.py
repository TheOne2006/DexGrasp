"""Fused centered short self-attention with saved FP32 softmax probabilities."""
import torch
import triton
import triton.language as tl


@triton.jit
def _read(ptr, b, h, r, d, strides: tl.constexpr, N: tl.constexpr):
    return tl.load(ptr + b*strides[0] + h*strides[1] + r[:, None]*strides[2] + d[None, :]*strides[3],
                   mask=r[:, None] < N, other=0.).to(tl.float32)


@triton.jit
def _tf32(x):
    return tl.inline_asm_elementwise("cvt.rna.tf32.f32 $0, $1;", constraints="=f,f",
                                     args=[x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _forward(Q,K,V,O,P, H:tl.constexpr,N:tl.constexpr,D:tl.constexpr, R:tl.constexpr,
             SQ:tl.constexpr, SK:tl.constexpr, SV:tl.constexpr):
    head = tl.program_id(0)
    b, h = head//H, head%H
    r, d = tl.arange(0,R), tl.arange(0,D)
    q = _read(Q,b,h,r,d,SQ,N)
    k = _read(K,b,h,r,d,SK,N)
    v = _read(V,b,h,r,d,SV,N)
    k = k-tl.sum(k,axis=0)[None,:]/N
    logits = tl.dot(q,tl.trans(_tf32(k)),input_precision="tf32")*(D**-0.5)
    logits = tl.where(r[None,:]<N,logits,-float('inf'))
    p = tl.exp(logits-tl.max(logits,axis=1)[:,None])
    p = p/tl.sum(p,axis=1)[:,None]
    o = tl.dot(_tf32(p),v,input_precision="tf32")
    tl.store(O+((b*N+r[:,None])*H+h)*D+d[None,:],o,mask=r[:,None]<N)
    tl.store(P+(head*N+r[:,None])*N+r[None,:],p,mask=(r[:,None]<N)&(r[None,:]<N))


@triton.jit
def _backward(Q,K,V,G,P,DQ,DK,DV,H:tl.constexpr,N:tl.constexpr,D:tl.constexpr,R:tl.constexpr,
              SQ:tl.constexpr,SK:tl.constexpr,SV:tl.constexpr,SG:tl.constexpr):
    head = tl.program_id(0)
    b,h = head//H,head%H
    r,d = tl.arange(0,R),tl.arange(0,D)
    q = _read(Q,b,h,r,d,SQ,N)
    k = _read(K,b,h,r,d,SK,N)
    v = _read(V,b,h,r,d,SV,N)
    g = _read(G,b,h,r,d,SG,N)
    k = k-tl.sum(k,axis=0)[None,:]/N
    p = tl.load(P+(head*N+r[:,None])*N+r[None,:], (r[:,None]<N)&(r[None,:]<N), other=0.)
    dp = tl.dot(g,tl.trans(v),input_precision="tf32")
    dl = _tf32(p*(dp-tl.sum(dp*p,axis=1)[:,None])*(D**-0.5))
    dq = tl.dot(dl,_tf32(k),input_precision="tf32")
    dk = tl.dot(tl.trans(dl),q,input_precision="tf32")
    dk -= tl.sum(dk,axis=0)[None,:]/N
    dv = tl.dot(tl.trans(_tf32(p)),g,input_precision="tf32")
    ofs = ((b*N+r[:,None])*H+h)*D+d[None,:]
    tl.store(DQ+ofs,dq,mask=r[:,None]<N)
    tl.store(DK+ofs,dk,mask=r[:,None]<N)
    tl.store(DV+ofs,dv,mask=r[:,None]<N)


def _new(q):
    b,h,n,d = q.shape
    return q.new_empty((b,n,h,d)).transpose(1,2)


@torch.library.custom_op("dexgrasp::short_attention", mutates_args=())
def attention(q:torch.Tensor,k:torch.Tensor,v:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    b,h,n,d=q.shape
    o=_new(q)
    p=q.new_empty((b,h,n,n),dtype=torch.float32)
    _forward[(b*h,)](q,k,v,o,p,h,n,d,triton.next_power_of_2(n),q.stride(),k.stride(),v.stride(),num_warps=4)
    return o,p


@attention.register_fake
def _fake(q,k,v):
    return _new(q),q.new_empty((*q.shape[:3],q.shape[2]),dtype=torch.float32)


@torch.library.custom_op("dexgrasp::short_attention_backward",mutates_args=())
def _grad(q:torch.Tensor,k:torch.Tensor,v:torch.Tensor,g:torch.Tensor,p:torch.Tensor)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    b,h,n,d=q.shape
    dq,dk,dv=_new(q),_new(q),_new(q)
    _backward[(b*h,)](q,k,v,g,p,dq,dk,dv,h,n,d,triton.next_power_of_2(n),
                       q.stride(),k.stride(),v.stride(),g.stride(),num_warps=4)
    return dq,dk,dv


@_grad.register_fake
def _fake_grad(q,k,v,g,p):
    return _new(q),_new(q),_new(q)


def _save(ctx,inputs,output):
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(*inputs,output[1])


def _autograd(ctx,g,_):
    q,k,v,p=ctx.saved_tensors
    return _grad(q,k,v,g,p)


attention.register_autograd(_autograd,setup_context=_save)
