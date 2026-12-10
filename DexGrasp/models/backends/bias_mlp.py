"""Fused BF16 geometry-bias MLP. Recompute its 64 hidden values on chip."""
import torch
import triton
import triton.language as tl


@triton.jit
def _hidden(X, W, B, rows, hidden, N):
    x0 = tl.load(X+2*rows, rows<N, other=0.).to(tl.float32)
    x1 = tl.load(X+2*rows+1, rows<N, other=0.).to(tl.float32)
    w0 = tl.load(W+2*hidden).to(tl.float32)
    w1 = tl.load(W+2*hidden+1).to(tl.float32)
    bias = tl.load(B+hidden).to(tl.float32)
    z = (x0[:,None]*w0[None,:] + x1[:,None]*w1[None,:] + bias[None,:]).to(tl.bfloat16).to(tl.float32)
    sigmoid = tl.sigmoid(z)
    activation = (z*sigmoid).to(tl.bfloat16)
    return x0,x1,z,sigmoid,activation


@triton.jit
def _fwd(X,W1,B1,W2,B2,Y,N:tl.constexpr,T:tl.constexpr):
    rows = tl.program_id(0)*T+tl.arange(0,T)
    h,o = tl.arange(0,64),tl.arange(0,16)
    _,_,_,_,a = _hidden(X,W1,B1,rows,h,N)
    w = tl.load(W2+o[None,:]*64+h[:,None],o[None,:]<8,other=0.)
    bias = tl.load(B2+o,o<8,other=0.).to(tl.float32)
    y = tl.dot(a,w)+bias[None,:]
    tl.store(Y+rows[:,None]*8+o[None,:],y,mask=(rows[:,None]<N)&(o[None,:]<8))


@triton.jit
def _bwd(X,W1,B1,W2,DY,DX,PART,N:tl.constexpr,T:tl.constexpr,NEED_X:tl.constexpr):
    group = tl.program_id(0)
    ng = tl.num_programs(0)
    h,o = tl.arange(0,64),tl.arange(0,16)
    g0 = tl.full((64,),0,tl.float32)
    g1 = tl.full((64,),0,tl.float32)
    gb = tl.full((64,),0,tl.float32)
    g2 = tl.full((16,64),0,tl.float32)
    gb2 = tl.full((16,),0,tl.float32)
    w = tl.load(W2+o[:,None]*64+h[None,:],o[:,None]<8,other=0.)
    for tile in range(group,triton.cdiv(N,T),ng):
        rows=tile*T+tl.arange(0,T)
        x0,x1,z,sigmoid,a = _hidden(X,W1,B1,rows,h,N)
        dy = tl.load(DY+rows[:,None]*8+o[None,:],(rows[:,None]<N)&(o[None,:]<8),other=0.)
        g2 += tl.dot(tl.trans(dy),a)
        gb2 += tl.sum(dy.to(tl.float32),axis=0)
        da = tl.dot(dy,w).to(tl.bfloat16).to(tl.float32)
        dz = (da*sigmoid*(1.+z*(1.-sigmoid))).to(tl.bfloat16).to(tl.float32)
        gb += tl.sum(dz,axis=0)
        g0 += tl.sum(x0[:,None]*dz,axis=0)
        g1 += tl.sum(x1[:,None]*dz,axis=0)
        if NEED_X:
            tl.store(DX+2*rows,tl.sum(dz*tl.load(W1+2*h)[None,:],axis=1),rows<N)
            tl.store(DX+2*rows+1,tl.sum(dz*tl.load(W1+2*h+1)[None,:],axis=1),rows<N)
    base = PART + group*712
    tl.store(base+2*h,g0)
    tl.store(base+2*h+1,g1)
    tl.store(base+128+h,gb)
    tl.store(base+192+o[:,None]*64+h[None,:],g2,o[:,None]<8)
    tl.store(base+704+o,gb2,o<8)


@torch.library.custom_op("dexgrasp::bias_mlp", mutates_args=())
def bias_mlp(x:torch.Tensor,w1:torch.Tensor,b1:torch.Tensor,w2:torch.Tensor,b2:torch.Tensor)->torch.Tensor:
    y=x.new_empty((*x.shape[:-1],8))
    n=x.numel()//2
    _fwd[(triton.cdiv(n,64),)](x,w1,b1,w2,b2,y,n,64)
    return y


@bias_mlp.register_fake
def _fake(x,w1,b1,w2,b2):
    return x.new_empty((*x.shape[:-1],8))


@torch.library.custom_op("dexgrasp::bias_mlp_backward", mutates_args=())
def _grad(x:torch.Tensor,w1:torch.Tensor,b1:torch.Tensor,w2:torch.Tensor,dy:torch.Tensor,need_x:bool)->tuple[torch.Tensor,torch.Tensor]:
    n=x.numel()//2
    groups=min(triton.cdiv(n,64),2048)
    partial=x.new_empty((groups,712),dtype=torch.float32)
    dx=torch.empty_like(x) if need_x else x.new_empty(0)
    _bwd[(groups,)](x,w1,b1,w2,dy.contiguous(),dx,partial,n,64,need_x)
    return dx,partial.sum(0).to(x.dtype)


@_grad.register_fake
def _fake_grad(x,w1,b1,w2,dy,need_x):
    return (torch.empty_like(x) if need_x else x.new_empty(0)),x.new_empty(712)


def _save(ctx,inputs,output):
    ctx.save_for_backward(*inputs[:4])
    ctx.need_x=inputs[0].requires_grad


def _autograd(ctx,dy):
    x,w1,b1,w2=ctx.saved_tensors
    dx,flat=_grad(x,w1,b1,w2,dy,ctx.need_x)
    return dx if ctx.need_x else None,flat[:128].reshape_as(w1),flat[128:192],flat[192:704].reshape_as(w2),flat[704:]


bias_mlp.register_autograd(_autograd,setup_context=_save)
