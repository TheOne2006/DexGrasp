"""Parallelize the long token reduction in NVFP4 weight gradients."""
import torch
import triton
import triton.language as tl


@triton.jit
def _scales(row, group, groups:tl.constexpr):
    return ((row[:,None]//128*(groups//4)+group[None,:]//4)*512+
            row[:,None]%32*16+(row[:,None]%128//32)*4+group[None,:]%4)


@triton.jit
def _splitk(A,B,SA,SB,PART,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
            BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,SPLITS:tl.constexpr):
    row=tl.program_id(0)*BM+tl.arange(0,BM)
    col=tl.program_id(1)*BN+tl.arange(0,BN)
    part=tl.program_id(2)
    nt=triton.cdiv(K,BK)
    q=tl.arange(0,BK//2)
    g=tl.arange(0,BK//16)
    acc=tl.full((BM,BN),0,tl.float32)
    for t in range(nt*part//SPLITS,nt*(part+1)//SPLITS):
        packed=t*(BK//2)+q
        group=t*(BK//16)+g
        # The source is padded to 128, so a 256-wide tile can have a half tail.
        a=tl.load(A+row[:,None]*(K//2)+packed[None,:],packed[None,:]<K//2,other=0)
        b=tl.load(B+col[:,None]*(K//2)+packed[None,:],packed[None,:]<K//2,other=0)
        sa=tl.load(SA+_scales(row,group,K//16),group[None,:]<K//16,other=0).to(tl.float8e4nv,bitcast=True)
        sb=tl.load(SB+_scales(col,group,K//16),group[None,:]<K//16,other=0).to(tl.float8e4nv,bitcast=True)
        acc=tl.dot_scaled(a,sa,'e2m1',tl.trans(b),sb,'e2m1',acc)
    tl.store(PART+part*M*N+row[:,None]*N+col[None,:],acc)


@triton.jit
def _finish(P,Y,NUM:tl.constexpr,SPLITS:tl.constexpr,BLOCK:tl.constexpr):
    ix=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    s=tl.arange(0,SPLITS)
    values=tl.load(P+s[:,None]*NUM+ix[None,:],ix[None,:]<NUM,other=0.)
    tl.store(Y+ix,tl.sum(values,axis=0),ix<NUM)


def product(a,b,sa,sb,bm=64,bn=64,bk=128,splits=8):
    m,khalf=a.shape
    n=b.shape[0];k=khalf*2
    assert b.shape[1]==khalf and m%bm==0 and n%bn==0 and k%128==0
    parts=torch.empty((splits,m,n),device=a.device,dtype=torch.float32)
    output=torch.empty((m,n),device=a.device,dtype=torch.bfloat16)
    _splitk[(m//bm,n//bn,splits)](a,b,sa,sb,parts,m,n,k,bm,bn,bk,splits,num_warps=4)
    _finish[(triton.cdiv(m*n,256),)](parts,output,m*n,splits,256)
    return output


@torch.library.custom_op('dexgrasp::parallel_fp4_wgrad',mutates_args=())
def parallel_wgrad(a:torch.Tensor,b:torch.Tensor,sa:torch.Tensor,sb:torch.Tensor,
                   bm:int,bn:int,bk:int,splits:int)->torch.Tensor:
    return product(a,b,sa,sb,bm,bn,bk,splits)


@parallel_wgrad.register_fake
def _fake(a,b,sa,sb,bm,bn,bk,splits):
    return a.new_empty((a.shape[0],b.shape[0]),dtype=torch.bfloat16)
