"""Numeric-only zero-channel RMS and original-float static parameter fusion."""
import math
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'research'))
from common.numeric import add, compact, matmul, mul, rescale
from common.orthogonal import rotate
N=768
EPSILON=128849  # nearest-even of N * 10^-5 * 2^24
SCALE_NUMERATOR=math.isqrt(N << 48)


def quantize(x, bits=12):
    y=np.rint(np.asarray(x,dtype=np.float64)*(1<<bits))
    if not np.all(np.isfinite(y)) or y.min()<-(1<<63) or y.max()>=(1<<63):
        raise OverflowError('static parameter encoding exceeds int64')
    return y.astype(np.int64)


def zero_rms(x, gamma=None, beta=None, label='ln', observe=lambda *args:None):
    """Scheme A sqrt/scale/floor normalization, no mean and no affine.

    The two unused parameters preserve the research block's LN callback shape.
    They are never applied. This is not an alternative production Node.
    """
    x=np.asarray(x)
    if x.ndim!=2 or x.shape[1]!=N: raise ValueError('native width768 required')
    z=x.copy();z[:,0]=0
    sums=[sum(int(v)**2 for v in row) for row in z]
    rad=[v+EPSILON for v in sums];roots=[math.isqrt(v) for v in rad]
    denominators=[max(v+1,64) for v in roots]
    b=compact(np.array([SCALE_NUMERATOR//v for v in denominators],dtype=object)[:,None])
    numerator=mul(z,b);out=rescale(numerator,12,False)
    for name,v,f in [('input',x,12),('centered',z,12),('square_sum',np.array(sums,dtype=object),24),
        ('radicand',np.array(rad,dtype=object),24),('root',np.array(roots,dtype=object),12),
        ('scale',b,12),('normalize_numerator',numerator,24),('normalized',out,12)]:
        observe(label+'.'+name,compact(v),f)
    assert np.all(out[:,0]==0)
    return out


def raw(state,key):
    return state[key].detach().numpy().astype(np.float64)


def hadamard(n):
    if n<1 or n&(n-1): raise ValueError('power of two required')
    h=np.ones((1,1))
    while len(h)<n: h=np.block([[h,h],[h,-h]])
    return h/np.sqrt(n)

H64=hadamard(64)

def heads(x):
    a=np.asarray(x)
    if a.shape[-1]!=768: raise ValueError('native head layout required')
    return (a.reshape(*a.shape[:-1],12,64)@H64).reshape(a.shape)

def real_parameters(state,layer,mode="r1"):
    """Original FP parameters -> real fusion/rotation -> one static encoding."""
    if mode not in ("r1","r1r2","r1r2r3"): raise ValueError("rotation mode")
    prefix=f'h.{layer}.'
    r=rotate(np.eye(N))
    def get(k):return raw(state,prefix+k)
    g1,b1=get('ln_1.weight'),get('ln_1.bias')
    g2,b2=get('ln_2.weight'),get('ln_2.bias')
    wq,bq=get('attn.c_attn.weight'),get('attn.c_attn.bias')
    wf,bf=get('mlp.c_fc.weight'),get('mlp.c_fc.bias')
    fp=dict(wq=r.T@(g1[:,None]*wq),bq=b1@wq+bq,
        wf=r.T@(g2[:,None]*wf),bf=b2@wf+bf,
        wo=rotate(get('attn.c_proj.weight')),bo=rotate(get('attn.c_proj.bias')),
        wp=rotate(get('mlp.c_proj.weight')),bp=rotate(get('mlp.c_proj.bias')))
    if mode in ('r1r2','r1r2r3'):
        for j in (0,1):
            fp['wq'][:,j*768:(j+1)*768]=heads(fp['wq'][:,j*768:(j+1)*768])
            fp['bq'][j*768:(j+1)*768]=heads(fp['bq'][j*768:(j+1)*768])
    if mode=='r1r2r3':
        fp['wq'][:,1536:]=heads(fp['wq'][:,1536:])
        fp['bq'][1536:]=heads(fp['bq'][1536:])
        fp['wo']=heads(fp['wo'].T).T
    return fp


def fused_parameters(state,layer):
    """Historical all-Q24 R1 wrapper; retains Q51 bias encoding."""
    fp=real_parameters(state,layer)
    ip={k:quantize(v,51 if k=='bo' else 12) for k,v in fp.items()}
    ip.update(g1=None,b1=None,g2=None,b2=None)
    return fp,ip


def head_parameters(state):
    r=rotate(np.eye(N));e=raw(state,'wte.weight');g=raw(state,'ln_f.weight');b=raw(state,'ln_f.bias')
    er=rotate(e)
    fused=r.T@(g[:,None]*e.T);fb=b@e.T
    transform=r.T@(g[:,None]*r);shift=rotate(b)
    return dict(embedding=quantize(er),position=quantize(rotate(raw(state,'wpe.weight'))),
        fused_weight=quantize(fused),fused_bias=quantize(fb,24),
        tied_transform=quantize(transform),tied_bias=quantize(shift)),dict(
        embedding=er,position=rotate(raw(state,'wpe.weight')),fused_weight=fused,fused_bias=fb,
        tied_transform=transform,tied_bias=shift)


def integer_heads(normalized,params):
    # Only last valid token is requested. The shared head uses literally the
    # same encoded ndarray as token embedding, not a separately rounded copy.
    l=normalized[-1:]
    fused=add(matmul(l,params['fused_weight']),params['fused_bias'])[0]
    tied_affine=add(rescale(matmul(l,params['tied_transform']),12,False),params['tied_bias'])
    tied=matmul(tied_affine,params['embedding'].T)[0]
    return fused,tied,tied_affine
