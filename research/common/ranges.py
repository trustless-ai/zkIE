"""Exact extrema and explicitly sample-only float quantiles."""
import numpy as np
from common.gpt2 import bits,CENTER

def range_row(name,x,f):
    x=np.asarray(x);lo,hi=int(x.min()),int(x.max());a=np.abs(x.astype(np.float64))
    return dict(stage=name,fraction_bits=f,min=lo,max=hi,maxabs=max(abs(lo),abs(hi)),bits=bits(lo,hi),
        shape=list(x.shape),elements=int(x.size),beyond_center=lo<-CENTER or hi>CENTER,
        p99=float(np.quantile(a,.99)),p999=float(np.quantile(a,.999)),p9999=float(np.quantile(a,.9999)))

def channel_stats(qkv):
    a=np.asarray(qkv).reshape(len(qkv),3,768).astype(np.float64)
    return np.stack([a.min(0),a.max(0),np.quantile(abs(a),.99,axis=0),np.quantile(abs(a),.999,axis=0),np.quantile(abs(a),.9999,axis=0)],axis=-1)
