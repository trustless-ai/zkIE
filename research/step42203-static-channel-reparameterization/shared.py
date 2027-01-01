"""Static parameter experiments; reuse existing research integer model kernels."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import importlib.util,sys,json,hashlib,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('residual22',ROOT/'research/step42202-unrotated-residual/shared.py');prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
c=prev.c;metrics=prev.metrics;block=prev.block;dump=prev.dump;sha=prev.sha
MODES=['baseline','remove_bias','center','qk_pow2','qk_real','qk_vo']
M=1<<28;VM=1<<27

def identity():return dict(center_q24=[0]*768,d=[1.]*768,e=[1.]*768)
def choose(lo,hi,mode):
    """Calibration only. Exact bias lattice first; ranges do not certify inputs."""
    lo=np.asarray(lo);hi=np.asarray(hi);cfg=identity()
    fail=(lo[1]<-M)|(hi[1]>=M)
    # Integer ties-to-even on midpoint /4096, without binary64 midpoint error.
    def rne(n,d):
        q,r=divmod(int(n),d);return q+(2*r>d or (2*r==d and q%2!=0))
    centers=np.array([4096*rne(int(a)+int(b),8192) if f else 0 for a,b,f in zip(lo[1],hi[1],fail)],dtype=np.int64)
    cfg['center_q24']=centers.tolist()
    a=np.maximum(np.abs(lo[0]),np.abs(hi[0])).astype(float)
    kl=lo[1]-centers;kh=hi[1]-centers;b=np.maximum(np.abs(kl),np.abs(kh)).astype(float)
    necessary=(lo[0]<-M)|(hi[0]>=M)|(kl<-M)|(kh>=M)
    feasible=[]
    if mode in ['qk_pow2','qk_real','qk_vo']:
        for j in np.flatnonzero(necessary):
            d=math.sqrt(b[j]/a[j]) if a[j]>0 and b[j]>0 else 1.
            if mode!='qk_real':d=2.**round(math.log2(d))
            cfg['d'][j]=d
            feasible.append(dict(channel=int(j),symmetric_product=int(max(abs(int(lo[0,j])),abs(int(hi[0,j]))))*int(max(abs(int(kl[j])),abs(int(kh[j])))),
                symmetric_possible=bool(a[j]*b[j]<=M*M),chosen_d=d,
                exact_signed_interval_fits=bool(lo[0,j]*d>=-M and hi[0,j]*d<=M-1 and kl[j]/d>=-M and kh[j]/d<=M-1)))
    if mode=='qk_vo':
        for j in np.flatnonzero((lo[2]<-VM)|(hi[2]>=VM)):cfg['e'][j]=.5
    cfg['calibration_before']={'min':lo.tolist(),'max':hi.tolist()};cfg['qk_candidates']=feasible
    return cfg

def transformed(state,layer,mode,cfg):
    p=c.parameters(state,layer)
    if mode=='baseline':return p,{}
    key=f'h.{layer}.';w=state[key+'attn.c_attn.weight'].numpy().astype(np.float64).copy();b=state[key+'attn.c_attn.bias'].numpy().astype(np.float64).copy()
    original_w=p['wq'].copy();original_b=p['bq'].copy();center=np.asarray(cfg['center_q24'],dtype=np.int64)
    if mode=='remove_bias':b[768:1536]=0
    else:b[768:1536]-=center.astype(float)/2**24
    d=np.asarray(cfg['d']);e=np.asarray(cfg['e']);factors=np.r_[d,1/d,e]
    w*=factors;b*=factors
    p['wq']=c.quantize(w);p['bq']=c.quantize(b)
    wo=state[key+'attn.c_proj.weight'].numpy().astype(np.float64)/e[:,None];p['wo']=c.quantize(wo)
    if mode=='center':
        assert np.array_equal(p['wq'],original_w)
        assert np.array_equal(p['bq'][768:1536],original_b[768:1536]-center//4096)
    # Exact rational check for binary factors; generic real scales are numerical.
    expected_w=original_w.astype(float)*factors;expected_b=original_b.astype(float)
    expected_b[768:1536]-=center/4096;expected_b*=factors
    if mode=='remove_bias':expected_b[768:1536]=0
    return p,dict(weight_maxabs=c.bound(p['wq']),bias_maxabs=c.bound(p['bq']),wo_maxabs=c.bound(p['wo']),
        integer_weight_scaling_exact=bool(np.array_equal(p['wq'].astype(float),expected_w)),integer_bias_scaling_exact=bool(np.array_equal(p['bq'].astype(float),expected_b)),
        changed_weight_entries=int(np.count_nonzero(p['wq']!=original_w)),changed_bias_entries=int(np.count_nonzero(p['bq']!=original_b)))

def setup(snapshot,fixture):
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert sha(snapshot/'model.safetensors')==c.WEIGHTS_SHA
    state=load_file(str(snapshot/'model.safetensors'))
    exp={f:np.fromfile(fixture/f'exp-q14-q{f}.i64le',dtype='<i8') for f in [12,15]}
    gt=np.fromfile('/data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le',dtype='<i8')
    return state,exp,gt

def channel_stats(qkv):
    a=qkv.reshape(len(qkv),3,768).astype(np.float64)
    return np.stack([a.min(0),a.max(0),np.quantile(abs(a),.99,axis=0),np.quantile(abs(a),.999,axis=0),np.quantile(abs(a),.9999,axis=0)],axis=-1)

def range_row(name,x,f):
    lo,hi=int(x.min()),int(x.max());return dict(stage=name,fraction_bits=f,min=lo,max=hi,bits=c.bits(lo,hi),elements=int(x.size),beyond_center=lo<-c.CENTER or hi>c.CENTER)
