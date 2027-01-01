"""Research-only power-of-two calibration. No production contract is inferred."""
import math
import numpy as np
from common import numeric as c
from common.rotated import quantize

TARGETS=(29,29,28)
MARGIN_NUMERATOR=15
MARGIN_DENOMINATOR=16

def initial_fraction(maxabs,bits,cap=24):
    if bits<2 or cap<12: raise ValueError('supported signed target / precision')
    a=float(maxabs)
    if not math.isfinite(a) or a<0: raise ValueError('finite nonnegative range required')
    if a==0:return cap
    limit=(1<<(bits-1))-1
    f=min(cap,math.floor(math.log2(limit)-math.log2(a)))
    # Correct floating log2 at exact powers/boundaries.
    while math.ldexp(a,f)>limit:f-=1
    while f<cap and math.ldexp(a,f+1)<=limit:f+=1
    return f

def signed_fits(lo,hi,bits):return -(1<<(bits-1))<=int(lo)<=int(hi)<(1<<(bits-1))

def select_port(inputs,weight,bias,bits,cap=24):
    """Only supplied calibration rows are inspected. Highest measured safe f.

    Float interval initializes the search; static parameters are quantized once
    from original fused floats for each candidate. 15/16 margin is empirical.
    A candidate below Q12 would require a separately reviewed weight encoding.
    """
    x=np.concatenate(inputs,axis=0)
    real=x.astype(np.float64)/4096@weight+bias
    a=float(np.max(np.abs(real)));initial=initial_fraction(a,bits,cap)
    limit=((1<<(bits-1))-1)*MARGIN_NUMERATOR//MARGIN_DENOMINATOR
    attempts=[]
    for f in range(cap,11,-1):
        w=quantize(weight,f-12);b=quantize(bias,f)
        y=c.add(c.matmul(x,w),b);lo,hi=int(y.min()),int(y.max())
        ok=signed_fits(lo,hi,bits) and max(abs(lo),abs(hi))<=limit
        attempts.append(dict(fraction_bits=f,weight_fraction_bits=f-12,min=lo,max=hi,accepted=ok))
        if ok:
            return w,b,dict(fraction_bits=f,weight_fraction_bits=f-12,target_signed_bits=bits,real_maxabs=a,initial_fraction_bits=initial,calibration_min=lo,calibration_max=hi,margin_limit=limit,attempts=attempts)
    raise ValueError('no Q12..Q24 candidate meets calibration range; no clipping or fallback')

def derived(fractions,probability_bits,weight_bits=12):
    fq,fk,fv=map(int,fractions)
    sf=fq+fk+3;cf=fv+int(probability_bits);pf=cf+int(weight_bits)
    if min(fq,fk,fv)<12 or max(fq,fk,fv)>24 or sf<14 or pf<12:raise ValueError('unsupported precision')
    return dict(q=fq,k=fk,v=fv,score=sf,softmax_shift=sf-14,probability=int(probability_bits),context=cf,projection=pf,residual_shift=pf-12)

def encode_other(fp,fractions,probability_bits):
    d=derived(fractions,probability_bits)
    p={k:quantize(fp[k],d['projection'] if k=='bo' else 12) for k in ['wo','bo','wf','bf','wp','bp']}
    p.update(qkv_fraction_bits=np.array(fractions),wo_fraction_bits=np.array(12),bo_fraction_bits=np.array(d['projection']))
    return p

def normalization_energy_columns(weight,bias):
    """Sufficient bound for zero-channel Scheme A; not a sample maximum."""
    t=math.isqrt(768<<48)
    w=np.asarray(weight,dtype=object)[1:];b=np.asarray(bias,dtype=object)
    out=[]
    for sq,l1,bb in zip((w*w).sum(0),abs(w).sum(0),b):
        n=t*t*int(sq);r=math.isqrt(n);r+=r*r<n
        out.append((r+4095)//4096+int(l1)+abs(int(bb)))
    return np.array(out,dtype=object)
