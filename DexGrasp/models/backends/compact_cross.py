"""Short cross-attention with a 21-row bias shared by all three hand stages."""
import torch
import triton
import triton.language as tl


@triton.jit
def _load(x,b,h,rows,cols,strides:tl.constexpr,N:tl.constexpr):
    return tl.load(x+b*strides[0]+h*strides[1]+rows[:,None]*strides[2]+cols[None,:]*strides[3],
                   mask=rows[:,None]<N,other=0.)


@triton.jit
def _scores(Q,K,B,b,h,r,j,d,sq:tl.constexpr,sk:tl.constexpr,sb:tl.constexpr):
    q=_load(Q,b,h,r,d,sq,63)
    k=_load(K,b,h,j,d,sk,128)
    bias=tl.load(B+b*sb[0]+h*sb[1]+(r[:,None]%21)*sb[2]+j[None,:]*sb[3])
    return q,k,tl.dot(q,tl.trans(k))*.125+bias.to(tl.float32)


@triton.jit
def _forward(Q,K,V,B,O,L,H:tl.constexpr,SQ:tl.constexpr,SK:tl.constexpr,SV:tl.constexpr,SB:tl.constexpr):
    idx=tl.program_id(0)
    b,h=idx//H,idx%H
    r,j,d=tl.arange(0,64),tl.arange(0,128),tl.arange(0,64)
    _,_,s=_scores(Q,K,B,b,h,r,j,d,SQ,SK,SB)
    mx=tl.max(s,1)
    p=tl.exp(s-mx[:,None])
    den=tl.sum(p,1)
    v=_load(V,b,h,j,d,SV,128)
    out=tl.dot((p/den[:,None]).to(tl.bfloat16),v)
    tl.store(O+((b*63+r[:,None])*H+h)*64+d[None,:],out,r[:,None]<63)
    tl.store(L+idx*63+r,mx+tl.log(den),r<63)


@triton.jit
def _backward(Q,K,V,B,G,L,DQ,DK,DV,DB,H:tl.constexpr,SQ:tl.constexpr,SK:tl.constexpr,
              SV:tl.constexpr,SB:tl.constexpr,SG:tl.constexpr):
    idx=tl.program_id(0)
    b,h=idx//H,idx%H
    r,j,d=tl.arange(0,64),tl.arange(0,128),tl.arange(0,64)
    q,k,s=_scores(Q,K,B,b,h,r,j,d,SQ,SK,SB)
    lse=tl.load(L+idx*63+r,r<63,other=float('inf'))
    p=tl.exp(s-lse[:,None])
    v=_load(V,b,h,j,d,SV,128)
    g=_load(G,b,h,r,d,SG,63)
    dp=tl.dot(g,tl.trans(v))
    ds=p*(dp-tl.sum(p*dp,1)[:,None])
    dsbf=(ds*.125).to(tl.bfloat16)
    dq=tl.dot(dsbf,k)
    dk=tl.dot(tl.trans(dsbf),q)
    dv=tl.dot(tl.trans(p.to(tl.bfloat16)),g)
    tl.store(DQ+((b*63+r[:,None])*H+h)*64+d[None,:],dq,r[:,None]<63)
    kv_offset=((b*128+j[:,None])*H+h)*64+d[None,:]
    tl.store(DK+kv_offset,dk)
    tl.store(DV+kv_offset,dv)
    joint=tl.arange(0,32)
    first=tl.broadcast_to(joint[:,None],(32,128))
    db=(tl.gather(ds,first,axis=0)+tl.gather(ds,first+21,axis=0)+tl.gather(ds,tl.minimum(first+42,63),axis=0))
    tl.store(DB+((b*21+joint[:,None])*128+j[None,:])*H+h,db,joint[:,None]<21)


def _out(x):
    b,h,n,d=x.shape
    return x.new_empty((b,n,h,d)).transpose(1,2)


@torch.library.custom_op('dexgrasp::compact_cross',mutates_args=())
def attention(q:torch.Tensor,k:torch.Tensor,v:torch.Tensor,bias:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    b,h,n,d=q.shape
    out=_out(q);lse=q.new_empty((b,h,n),dtype=torch.float32)
    _forward[(b*h,)](q,k,v,bias,out,lse,h,q.stride(),k.stride(),v.stride(),bias.stride(),num_warps=4)
    return out,lse


@attention.register_fake
def _fake(q,k,v,bias):
    return _out(q),q.new_empty(q.shape[:3],dtype=torch.float32)


def _db(bias):
    b,h,n,k=bias.shape
    return bias.new_empty((b,n,k,h)).permute(0,3,1,2)


@torch.library.custom_op('dexgrasp::compact_cross_grad',mutates_args=())
def _grad(q:torch.Tensor,k:torch.Tensor,v:torch.Tensor,bias:torch.Tensor,g:torch.Tensor,l:torch.Tensor)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    dq,dk,dv,db=_out(q),_out(k),_out(v),_db(bias)
    b,h,n,d=q.shape
    _backward[(b*h,)](q,k,v,bias,g,l,dq,dk,dv,db,h,q.stride(),k.stride(),v.stride(),bias.stride(),g.stride(),num_warps=8)
    return dq,dk,dv,db


@_grad.register_fake
def _fake_grad(q,k,v,bias,g,l):
    return _out(q),_out(k),_out(v),_db(bias)


def _save(ctx,inputs,output):
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(*inputs,output[1])


def _vjp(ctx,g,_):
    q,k,v,bias,l=ctx.saved_tensors
    return _grad(q,k,v,bias,g,l)


attention.register_autograd(_vjp,setup_context=_save)
