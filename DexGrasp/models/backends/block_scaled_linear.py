"""NVFP4 training projections with block-scaled weights and FP32 optimizer state.

Rowwise activation and gradient scales can differ between orientations. Optional
rotation affects only the transposed operands used to form the weight gradient.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _blocked_offset(rows, groups, n_groups: tl.constexpr):
    return (((rows[:, None] // 128 * (n_groups // 4) + groups[None, :] // 4) * 512)
            + (rows[:, None] % 32) * 16 + (rows[:, None] % 128 // 32) * 4 + groups[None, :] % 4)


@triton.jit
def _pack_pairs(code, R: tl.constexpr, C: tl.constexpr):
    lo, hi = tl.split(tl.reshape(code, (R, C // 2, 2)))
    return lo | (hi << 4)


@triton.jit
def _native_pack(value, R:tl.constexpr, C:tl.constexpr):
    lo,hi=tl.split(tl.reshape(value,(R,C//2,2)))
    return tl.inline_asm_elementwise(
        "{ .reg .b8 packed; cvt.rn.satfinite.e2m1x2.f32 packed, $2, $1; cvt.u32.u8 $0, packed; }",
        constraints="=r,f,f", args=[lo,hi],dtype=tl.uint32,is_pure=True,pack=1).to(tl.uint8)


@triton.jit
def _rotate_token_groups(transposed, C:tl.constexpr, R:tl.constexpr):
    # Four butterfly stages apply H16 D / 4 across the padded token dimension.
    # A fixed sign mask is shared by dY and X, including when M is not divisible by 16.
    row = tl.arange(0, R)
    sign = tl.where(((0x96B1 >> (row % 16)) & 1) != 0, -1., 1.)
    values = transposed * sign[None, :]
    for level in tl.static_range(4):
        bit = 1 << level
        peer_index = tl.broadcast_to((row ^ bit)[None, :], (C, R))
        peer = tl.gather(values, peer_index, axis=1)
        values = tl.where((row & bit)[None, :] == 0, values + peer, peer - values)
    return values * 0.25


@triton.jit
def _e2m1_magnitude(units):
    return (0.5 * ((units > 0.25).to(tl.float32) + (units >= 0.75).to(tl.float32)
                + (units > 1.25).to(tl.float32) + (units >= 1.75).to(tl.float32))
         + (units > 2.5).to(tl.float32) + (units >= 3.5).to(tl.float32)
         + 2.0 * (units > 5.0).to(tl.float32))


@triton.jit
def _weight_scale_error(tiles, scale, GUARD_GAIN:tl.constexpr):
    expanded = scale[:, None, :, None]
    error = tiles - expanded * _e2m1_magnitude(tiles / expanded)
    mse = tl.sum(tl.sum(error * error, axis=3), axis=1)
    if GUARD_GAIN:
        projection = tl.abs(tl.sum(tl.sum(tiles * error, axis=3), axis=1))
    else:
        projection = 0.
    return mse, projection


@triton.jit
def _nearby_weight_scale(tiles, scale, GUARD_GAIN:tl.constexpr=False):
    best = scale
    error, initial_projection = _weight_scale_error(tiles, scale, GUARD_GAIN)
    code = scale.to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
    for offset in tl.static_range(4):
        # Four neighbours on the positive finite E4M3 grid; retain old scales on ties.
        delta = offset - 2 if offset < 2 else offset - 1
        bits = tl.minimum(tl.maximum(code + delta, 1), 126).to(tl.uint8)
        candidate = bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        distance, projection = _weight_scale_error(tiles, candidate, GUARD_GAIN)
        better = distance < error
        if GUARD_GAIN:
            better = better & (projection <= initial_projection)
        best = tl.where(better, candidate, best)
        error = tl.where(better, distance, error)
    return best


@triton.jit
def _fit_weight_scale(tiles, scale):
    # Fit E4M3 scale with fixed nearest E2M1 payloads; requantize after fitting.
    q = _e2m1_magnitude(tiles / scale[:, None, :, None])
    numerator = tl.sum(tl.sum(tiles * q, axis=3), axis=1)
    denominator = tl.sum(tl.sum(q * q, axis=3), axis=1)
    optimum = numerator / tl.where(denominator > 0, denominator, 1.)
    fitted = tl.clamp(optimum, 0.001953125, 448.).to(tl.float8e4nv).to(tl.float32)
    return tl.where(denominator > 0, fitted, scale)


@triton.jit
def _quant(X, A, AT, S, ST, M: tl.constexpr, K: tl.constexpr, MP: tl.constexpr, KP: tl.constexpr,
           RS: tl.constexpr, CS: tl.constexpr, GAIN: tl.constexpr, R: tl.constexpr, C: tl.constexpr, NATIVE:tl.constexpr, ROWWISE:tl.constexpr, BIAS, DERIV, GELU:tl.constexpr, GAIN_PTR=None, TRANSPOSE:tl.constexpr=True, ROTATE_WGRAD:tl.constexpr=False, FIT_WEIGHT:tl.constexpr=0):
    rb, cb = tl.program_id(0) * R, tl.program_id(1) * C
    row, col = rb + tl.arange(0,R), cb + tl.arange(0,C)
    x = tl.load(X+row[:,None]*RS+col[None,:]*CS, (row[:,None]<M)&(col[None,:]<K),other=0.).to(tl.float32)
    if GELU:
        z = (x/64. + tl.load(BIAS+col,col<K,other=0.)[None,:]).to(tl.bfloat16).to(tl.float32)
        cdf = .5+.5*tl.erf(z*.7071067811865476)
        derivative = cdf + .3989422804014327*z*tl.exp(-.5*z*z)
        code = tl.minimum(tl.maximum((derivative+.14)*192.+.5,0.),255.).to(tl.uint8)
        tl.store(DERIV+row[:,None]*K+col[None,:],code,(row[:,None]<M)&(col[None,:]<K))
        x = tl.where((row[:,None]<M)&(col[None,:]<K),(cdf*z).to(tl.bfloat16).to(tl.float32),0.)
    gain = GAIN if GAIN_PTR is None else tl.load(GAIN_PTR).to(tl.float32)
    if ROWWISE:
        rs = tl.max(tl.reshape(tl.abs(x)*gain,(R,C//16,16)),axis=2)
        column = tl.trans(x)
        if ROTATE_WGRAD:
            column = _rotate_token_groups(column, C, R)
            if GAIN_PTR is not None:
                # The largest rotated entry can grow by 4. dW restores this factor.
                column *= 0.25
        cs = tl.max(tl.reshape(tl.abs(column)*gain,(C,R//16,16)),axis=2)
        row_scales = tl.minimum(tl.maximum(rs/6.,.001953125),448.).to(tl.float8e4nv).to(tl.float32)
        col_scales = tl.minimum(tl.maximum(cs/6.,.001953125),448.).to(tl.float8e4nv).to(tl.float32)
    else:
        tiles = tl.reshape(tl.abs(x)*gain, (R//16,16,C//16,16))
        amax = tl.max(tl.max(tiles,axis=3),axis=1)
        scale = tl.minimum(tl.maximum(amax/6., 0.001953125),448.).to(tl.float8e4nv).to(tl.float32)
        if FIT_WEIGHT == 1:
            scale = _fit_weight_scale(tiles, scale)
        elif FIT_WEIGHT >= 2:
            scale = _nearby_weight_scale(tiles, scale, FIT_WEIGHT == 3)
        row_scales = tl.reshape(tl.broadcast_to(scale[:,None,:],(R//16,16,C//16)),(R,C//16))
        col_scales = tl.reshape(tl.broadcast_to(tl.trans(scale)[:,None,:],(C//16,16,R//16)),(C,R//16))
    if NATIVE:
        rv=tl.reshape(tl.reshape(x*gain,(R,C//16,16))/row_scales[:,:,None],(R,C))
        if ROWWISE:
            cv=tl.reshape(tl.reshape(column*gain,(C,R//16,16))/col_scales[:,:,None],(C,R))
        else:
            cv=tl.trans(rv)
        qr=_native_pack(rv,R,C)
        if TRANSPOSE: qc=_native_pack(cv,C,R)
    else:
        absolute = tl.reshape(tl.reshape(tl.abs(x)*gain,(R,C//16,16))/row_scales[:,:,None],(R,C))
        # Midpoints between positive E2M1 values 0,.5,1,1.5,2,3,4,6. Ties select the even code.
        mag = ((absolute>.25).to(tl.uint8)+(absolute>=.75).to(tl.uint8)+(absolute>1.25).to(tl.uint8)
               +(absolute>=1.75).to(tl.uint8)+(absolute>2.5).to(tl.uint8)+(absolute>=3.5).to(tl.uint8)
               +(absolute>5.).to(tl.uint8))
        code = mag | ((x<0).to(tl.uint8)<<3)
        qr=_pack_pairs(code,R,C)
        if TRANSPOSE: qc=_pack_pairs(tl.trans(code),C,R)
    tl.store(A+row[:,None]*(KP//2)+cb//2+tl.arange(0,C//2)[None,:],qr)
    if TRANSPOSE: tl.store(AT+col[:,None]*(MP//2)+rb//2+tl.arange(0,R//2)[None,:],qc)
    tl.store(S+_blocked_offset(row,cb//16+tl.arange(0,C//16),KP//16),row_scales.to(tl.float8e4nv).to(tl.uint8,bitcast=True))
    if TRANSPOSE: tl.store(ST+_blocked_offset(col,rb//16+tl.arange(0,R//16),MP//16),col_scales.to(tl.float8e4nv).to(tl.uint8,bitcast=True))


def _buffers(x):
    m,k=x.shape
    mp,kp=triton.cdiv(m,128)*128,triton.cdiv(k,128)*128
    return tuple(torch.empty(shape, device=x.device, dtype=torch.uint8) for shape in
                 ((mp,kp//2),(kp,mp//2),(mp*kp//16,),(kp*mp//16,)))


@torch.library.custom_op('dexgrasp::quant_dual_fp4',mutates_args=())
def _quant_dual(x:torch.Tensor, gain:int,native:bool,rowwise:bool,rotate:bool=False,fit_weight:int=0)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    a,at,s,st=_buffers(x)
    mp,kp=a.shape[0],at.shape[0]
    _quant[(mp//32,kp//64)](x,a,at,s,st,*x.shape,mp,kp,*x.stride(),gain,32,64,native,rowwise,x,x,False,ROTATE_WGRAD=rotate,FIT_WEIGHT=fit_weight,num_warps=4)
    return a,at,s,st


@_quant_dual.register_fake
def _fake_quant(x,gain,native,rowwise,rotate=False,fit_weight=0):
    return _buffers(x)


def gradient_gain(g):
    """AD1: leave 25% headroom in E2M1 x E4M3, using a device scalar."""
    return _gain_from_amax(g.detach().abs().amax().float())


def _gain_from_amax(maximum):
    exponent = (torch.log2(2016.0 / maximum.clamp_min(2.0**-30))).floor().clamp(-16, 30)
    # Preserve non-finite inputs for the training guard after dequantization.
    return torch.where(maximum.isfinite(), torch.exp2(exponent), torch.full_like(maximum, float('nan')))


@torch.library.custom_op('dexgrasp::quant_gradient_fp4', mutates_args=())
def _quant_gradient(x:torch.Tensor,gain:torch.Tensor,native:bool,rotate:bool=False)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    a,at,s,st=_buffers(x)
    mp,kp=a.shape[0],at.shape[0]
    _quant[(mp//32,kp//64)](x,a,at,s,st,*x.shape,mp,kp,*x.stride(),1,32,64,
                              native,native,x,x,False,gain,ROTATE_WGRAD=rotate,num_warps=4)
    return a,at,s,st


@_quant_gradient.register_fake
def _fake_gradient(x,gain,native,rotate=False):
    return _buffers(x)


def _pack_backward(g,native,adaptive,rotate,maximum=None):
    if adaptive:
        gain=gradient_gain(g) if maximum is None else _gain_from_amax(maximum)
        return _quant_gradient(g,gain,native,rotate), gain.reciprocal()
    return _quant_dual(g,4096,native,native), 1/4096


@torch.library.custom_op('dexgrasp::quant_gelu_fp4',mutates_args=())
def _quant_gelu(x:torch.Tensor,bias:torch.Tensor,m:int,native:bool,rotate:bool=False)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    n=bias.numel()
    actual=x[:m,:n]
    a,at,sa,sat=_buffers(actual)
    derivative=torch.empty((m,n),dtype=torch.uint8,device=x.device)
    mp,kp=a.shape[0],at.shape[0]
    _quant[(mp//32,kp//64)](x,a,at,sa,sat,m,n,mp,kp,*x.stride(),1,32,64,native,native,bias,derivative,True,ROTATE_WGRAD=rotate,num_warps=4)
    return a,at,sa,sat,derivative


@_quant_gelu.register_fake
def _fake_gelu(x,bias,m,native,rotate=False):
    actual=x[:m,:bias.numel()]
    return (*_buffers(actual),actual.new_empty(actual.shape,dtype=torch.uint8))


@torch.library.custom_op('dexgrasp::nvfp4_mm',mutates_args=())
def _mm(a:torch.Tensor, b:torch.Tensor, sa:torch.Tensor, sb:torch.Tensor)->torch.Tensor:
    return torch._scaled_mm(a.view(torch.float4_e2m1fn_x2), b.view(torch.float4_e2m1fn_x2).T,
                            scale_a=sa.view(torch.float8_e4m3fn),scale_b=sb.view(torch.float8_e4m3fn),
                            out_dtype=torch.bfloat16, use_fast_accum=False)


@_mm.register_fake
def _fake_mm(a,b,sa,sb):
    return torch.empty((a.shape[0],b.shape[0]),device=a.device,dtype=torch.bfloat16)


def _weight_gradient(a, b, sa, sb, split):
    if split:
        from .wgrad_policy import PLANS
        plan = PLANS.get((a.shape[0], b.shape[0], 2 * a.shape[1]))
        if plan is not None:
            from .split_wgrad import parallel_wgrad
            return parallel_wgrad(a, b, sa, sb, *plan)
    return _mm(a, b, sa, sb)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,b,native,adaptive,rotate,fit_weight,split):
        ctx.split=split
        ctx.rotate=rotate
        ctx.adaptive=adaptive
        ctx.native=native
        a,at,sa,sat=_quant_dual(x.reshape(-1,x.shape[-1]),1,native,native,rotate)
        weight,wt,sw,swt=_quant_dual(w,64,native,False,fit_weight=fit_weight)
        y=_mm(a,weight,sa,sw)
        ctx.save_for_backward(at,sat,wt,swt)
        ctx.shape=x.shape
        ctx.out_channels=w.shape[0]
        return (y[:x.numel()//x.shape[-1],:w.shape[0]]/64+b).reshape(*x.shape[:-1],w.shape[0])

    @staticmethod
    def backward(ctx,dy):
        at,sat,wt,swt=ctx.saved_tensors
        g=dy.reshape(-1,ctx.out_channels)
        (q,qt,sq,sqt), inv_gain=_pack_backward(g,ctx.native,ctx.adaptive,ctx.rotate)
        dx=_mm(q,wt,sq,swt)[:g.shape[0],:ctx.shape[-1]]*(inv_gain/64)
        dw=_weight_gradient(qt,at,sqt,sat,ctx.split)[:ctx.out_channels,:ctx.shape[-1]]*(inv_gain*4 if ctx.rotate else inv_gain)
        return dx.reshape(ctx.shape),dw,g.sum(0,dtype=torch.float32),None,None,None,None,None


def _precision_args(recipe):
    rotate = recipe == 'nvfp4_rht'
    fit_weight = {'nvfp4_weight_lsq': 1, 'nvfp4_weight_neighbors': 2, 'nvfp4_weight_gain_guard': 3}.get(recipe, 0)
    adaptive = rotate or fit_weight != 0 or recipe == 'nvfp4_row_adaptive'
    rowwise = adaptive or recipe == 'nvfp4_row'
    return rowwise, adaptive, rotate, fit_weight


def linear(x,w,b,recipe='nvfp4',split_weight_gradient=False):
    if recipe == 'fp8':
        from .dual_fp8 import linear as fp8_linear
        return fp8_linear(x,w,b)
    return _Linear.apply(x.bfloat16(), w.bfloat16(), b.bfloat16(),
                         *_precision_args(recipe), split_weight_gradient)

class _FeedForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w1,b1,w2,b2,native,adaptive,rotate,fit_weight,split,fused_grad_amax):
        ctx.fused_grad_amax=fused_grad_amax
        ctx.split=split
        ctx.rotate=rotate
        ctx.adaptive=adaptive
        a,at,sa,sat=_quant_dual(x.reshape(-1,x.shape[-1]),1,native,native,rotate)
        wa,wat,swa,swat=_quant_dual(w1,64,native,False,fit_weight=fit_weight)
        wb,wbt,swb,swbt=_quant_dual(w2,64,native,False,fit_weight=fit_weight)
        mid=_mm(a,wa,sa,swa)
        m=x.numel()//x.shape[-1]
        h,ht,sh,sht,deriv=_quant_gelu(mid,b1,m,native,rotate)
        out=_mm(h,wb,sh,swb)
        ctx.save_for_backward(at,sat,wat,swat,ht,sht,wbt,swbt,deriv)
        ctx.shape=x.shape
        ctx.native=native
        return (out[:m,:w2.shape[0]]/64+b2).reshape(*x.shape[:-1],w2.shape[0])

    @staticmethod
    def backward(ctx,dy):
        at,sat,wat,swat,ht,sht,wbt,swbt,deriv=ctx.saved_tensors
        g=dy.reshape(-1,dy.shape[-1])
        (q,qt,sq,sqt), inv_gain=_pack_backward(g,ctx.native,ctx.adaptive,ctx.rotate)
        dh=_mm(q,wbt,sq,swbt)[:deriv.shape[0],:deriv.shape[1]]
        dw2=_weight_gradient(qt,ht,sqt,sht,ctx.split)[:g.shape[1],:deriv.shape[1]]*(inv_gain*4 if ctx.rotate else inv_gain)
        maximum = None
        if ctx.fused_grad_amax:
            from .gelu_grad_amax import gelu_grad_amax
            dz, partial = gelu_grad_amax(dh, deriv, inv_gain)
            maximum = partial.amax()
        else:
            dz=(dh.float()*(deriv.float()/192.-.14)*(inv_gain/64)).bfloat16()
        (q,qt,sq,sqt), inv_gain=_pack_backward(dz,ctx.native,ctx.adaptive,ctx.rotate,maximum)
        dx=_mm(q,wat,sq,swat)[:g.shape[0],:ctx.shape[-1]]*(inv_gain/64)
        dw1=_weight_gradient(qt,at,sqt,sat,ctx.split)[:deriv.shape[1],:ctx.shape[-1]]*(inv_gain*4 if ctx.rotate else inv_gain)
        return dx.reshape(ctx.shape),dw1,dz.sum(0,dtype=torch.float32),dw2,g.sum(0,dtype=torch.float32),None,None,None,None,None,None


def feed_forward(net,x,recipe,split_weight_gradient=False,fused_grad_amax=False):
    return _FeedForward.apply(x.bfloat16(),net[0].weight.bfloat16(),net[0].bias.bfloat16(),
                              net[2].weight.bfloat16(),net[2].bias.bfloat16(),
                              *_precision_args(recipe), split_weight_gradient, fused_grad_amax)

def _row_buffers(x):
    m,k=x.shape
    mp,kp=triton.cdiv(m,128)*128,triton.cdiv(k,128)*128
    return x.new_empty((mp,kp//2),dtype=torch.uint8),x.new_empty(mp*kp//16,dtype=torch.uint8)


@torch.library.custom_op('dexgrasp::ad_forward_fp4_row',mutates_args=())
def _row_quant(x:torch.Tensor,gain:int,rowwise:bool)->tuple[torch.Tensor,torch.Tensor]:
    a,s=_row_buffers(x)
    mp,kp=a.shape[0],a.shape[1]*2
    _quant[(mp//32,kp//64)](x,a,a,s,s,*x.shape,mp,kp,*x.stride(),gain,32,64,True,rowwise,
                              x,x,False,None,False,num_warps=4)
    return a,s


@_row_quant.register_fake
def _fake_row_quant(x,gain,rowwise):
    return _row_buffers(x)


class _ForwardOnlyLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,b):
        flat=x.reshape(-1,x.shape[-1])
        a,sa=_row_quant(flat,1,True)
        weight,sw=_row_quant(w,64,False)
        out=_mm(a,weight,sa,sw)[:flat.shape[0],:w.shape[0]]/64+b
        ctx.save_for_backward(flat,w)
        ctx.shape=x.shape
        return out.reshape(*x.shape[:-1],w.shape[0])

    @staticmethod
    def backward(ctx,dy):
        x,w=ctx.saved_tensors
        g=dy.reshape(-1,dy.shape[-1]).bfloat16()
        with torch.autocast('cuda',enabled=False):
            dx=g @ w
            dw=g.T @ x
        return dx.view(ctx.shape),dw,g.sum(0,dtype=torch.float32)


def forward_only_ffn(net,x):
    op=_ForwardOnlyLinear.apply
    y=op(x.bfloat16(),net[0].weight.bfloat16(),net[0].bias.bfloat16())
    return op(net[1](y),net[2].weight.bfloat16(),net[2].bias.bfloat16())
