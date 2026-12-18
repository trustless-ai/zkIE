#!/usr/bin/env python3
"""Compute exact binary32 fixed-point fraction histograms and frozen validation."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
import argparse, collections, csv, json, math
from pathlib import Path
import numpy as np
P=2**64-2**32+1
BITS=[0,4,8,12,16,20,24,28,32,40,48,64,96,149]

def frac_bits(x):
    u=x.view(np.uint32); a=u & np.uint32(0x7fffffff); exp=(a>>np.uint32(23)).astype(np.int32); mant=a & np.uint32(0x7fffff)
    sig=np.where(exp>0,mant|np.uint32(0x800000),mant).astype(np.uint32)
    # ctz(0) is irrelevant; zero is handled separately.
    tz=np.zeros(sig.shape,dtype=np.int32); t=sig.copy()
    for _ in range(23):
        even=(t!=0)&((t&1)==0); tz+=even; t=np.where(even,t>>1,t)
    f=np.where(exp>0,150-exp-tz,149-tz); return np.where(a==0,0,np.maximum(f,0)).astype(np.int32)

def accumulate(acc,x):
    acc['source_dtypes'][str(np.asarray(x).dtype)]+=int(np.asarray(x).size); x=np.asarray(x,dtype=np.float32).reshape(-1); raw=x.view(np.uint32); ax=raw & np.uint32(0x7fffffff); ex=(ax>>23)&255; mant=ax&0x7fffff
    finite=np.isfinite(x); z=(ax==0); sub=(ex==0)&(mant!=0)
    for k,n in [('count',len(x)),('finite',finite.sum()),('nan',np.isnan(x).sum()),('pos_inf',np.isposinf(x).sum()),('neg_inf',np.isneginf(x).sum()),('pos_zero',((raw==0)).sum()),('neg_zero',(raw==0x80000000).sum()),('subnormal',sub.sum())]: acc[k]+=int(n)
    for k,c in zip(*np.unique(ex,return_counts=True)): acc['exponent'][str(int(k))]+=int(c)
    valid=x[finite];
    if not len(valid): return
    acc['min']=min(acc['min'],float(valid.min())); acc['max']=max(acc['max'],float(valid.max()))
    nz=np.abs(valid[valid!=0]);
    if len(nz): acc['min_nonzero_abs']=min(acc['min_nonzero_abs'],float(nz.min()))
    fb=frac_bits(valid); counts=np.bincount(fb,minlength=150)
    for i,c in enumerate(counts): acc['frac_hist'][i]+=int(c)
    # Effective significant bits = 24 minus trailing zero bits of normal significand; subnormal is separately categorized.
    bits=valid.view(np.uint32); e=(bits>>23)&255; m=bits&0x7fffff; sig=np.where(e>0,m|0x800000,m).astype(np.uint32); tz=np.zeros(len(sig),dtype=np.int32); t=sig.copy()
    for _ in range(23):
        ev=(t!=0)&((t&1)==0); tz+=ev; t=np.where(ev,t>>1,t)
    meaningful=np.where(sig==0,0,np.floor(np.log2(np.maximum(sig,1))).astype(np.int32)+1-tz)
    for k,c in zip(*np.unique(meaningful,return_counts=True)): acc['significand_bits'][str(int(k))]+=int(c)
    x64=valid.astype(np.float64)
    for b in BITS:
        q=np.ldexp(np.rint(np.ldexp(x64,b)),-b); err=np.abs(q-x64); rel=np.divide(err,np.abs(x64),out=np.zeros_like(err),where=x64!=0)
        # For binary32, nextafter gives local spacing; zeros and nonfinite excluded.
        ulp=np.abs(np.nextafter(valid,np.float32(np.inf),dtype=np.float32).astype(np.float64)-x64); ue=np.divide(err,ulp,out=np.zeros_like(err),where=(ulp>0)&np.isfinite(ulp))
        r=acc['errors'][str(b)]; r['exact']+=int(np.count_nonzero(err==0)); r['max_abs']=max(r['max_abs'],float(err.max())); r['max_rel']=max(r['max_rel'],float(rel.max())); r['max_ulp']=max(r['max_ulp'],float(ue.max()))

def fresh(): return {'source_dtypes':collections.Counter(),'count':0,'finite':0,'nan':0,'pos_inf':0,'neg_inf':0,'pos_zero':0,'neg_zero':0,'subnormal':0,'min':float('inf'),'max':float('-inf'),'min_nonzero_abs':float('inf'),'frac_hist':[0]*150,'exponent':collections.Counter(),'significand_bits':collections.Counter(),'errors':{str(b):{'exact':0,'max_abs':0.,'max_rel':0.,'max_ulp':0.} for b in BITS}}
def finish(a):
    h=a['frac_hist']; n=sum(h)
    if n:
        v=np.arange(150); counts=np.asarray(h,dtype=np.int64); cum=np.cumsum(counts)
        q=lambda f:int(np.searchsorted(cum,math.ceil(f*n),side='left'))
        a['frac_summary']={'min':int(np.flatnonzero(counts)[0]),'max':int(np.flatnonzero(counts)[-1]),'mean':float(np.dot(v,counts)/n),'median':q(.5),'p90':q(.9),'p95':q(.95),'p99':q(.99),'p999':q(.999)}
    else: a['frac_summary']=None
    for key in ['min','max','min_nonzero_abs']:
        if not math.isfinite(a[key]): a[key]=None
    return a

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('root',type=Path); ap.add_argument('output',type=Path); args=ap.parse_args(); args.output.mkdir(exist_ok=False)
    meta=json.loads((args.root/'manifest.json').read_text()); accum={}; case_summaries=[]
    for case in meta['cases']:
        with np.load(args.root/case['path']) as data:
            for node in data.files:
                x=data[node]; variants=[(node,x)]
                if node.endswith('.softmax.input'):
                    n=x.shape[-1]; m=np.tril(np.ones((n,n),dtype=bool)); variants=[(node+'.valid',x[...,m]),(node+'.mask',x[...,~m])]
                for key,v in variants:
                    a=accum.setdefault((case['split'],key),fresh()); accumulate(a,v)
                    finite=np.asarray(v[np.isfinite(v)],dtype=np.float32); fb=frac_bits(finite) if finite.size else np.array([],dtype=np.int32)
                    case_summaries.append({'split':case['split'],'case':case['name'],'node':key,'n':int(v.size),'fmax':int(fb.max()) if len(fb) else None,'max_abs':float(np.abs(finite).max()) if len(finite) else None})
        print(case['split'],case['name'],flush=True)
    data={sp:{node:finish(a) for (s,node),a in accum.items() if s==sp} for sp in ['calibration','validation']}
    candidates={}; failures=[]
    for node,a in data['calibration'].items():
        if node.endswith('.mask') or not a['finite']: continue
        b=a['frac_summary']['max']; bound=max(abs(a['min']),abs(a['max'])); scaled=math.ceil(math.ldexp(bound,b)); signed_bits=max(1,scaled.bit_length()+1)
        candidates[node]={'fractional_bits':b,'observed_max_abs':bound,'scaled_abs_max_ceiling':str(scaled),'signed_bits':signed_bits,'fits_centered_goldilocks':scaled<P//2,'selection':'maximum exact fractional bits and maximum absolute value observed on calibration only'}
    for row in case_summaries:
        if row['split']!='validation' or row['node'] not in candidates or row['fmax'] is None: continue
        c=candidates[row['node']]
        if row['fmax']>c['fractional_bits'] or row['max_abs']>c['observed_max_abs']: failures.append({**row,'candidate_fractional_bits':c['fractional_bits'],'candidate_abs_bound':c['observed_max_abs']})
    (args.output/'statistics.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n'); (args.output/'candidates.json').write_text(json.dumps(candidates,indent=2,allow_nan=False)+'\n'); (args.output/'failures.json').write_text(json.dumps(failures,indent=2,allow_nan=False)+'\n'); (args.output/'case_summaries.json').write_text(json.dumps(case_summaries,indent=2,allow_nan=False)+'\n')
    with (args.output/'nodes.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator="\n"); w.writerow(['split','node','count','finite','min','max','min_nonzero_abs','pos_zero','neg_zero','subnormal','nan','pos_inf','neg_inf','f_min','f_max','f_mean','f_median','f_p90','f_p95','f_p99','f_p999','signed_bits_cal','fits_goldilocks_cal'])
        for split,nodes in data.items():
            for node,a in sorted(nodes.items()):
                s=a['frac_summary'] or {}; c=candidates.get(node,{})
                w.writerow([split,node,*[a[k] for k in ['count','finite','min','max','min_nonzero_abs','pos_zero','neg_zero','subnormal','nan','pos_inf','neg_inf']],*[s.get(k) for k in ['min','max','mean','median','p90','p95','p99','p999']],c.get('signed_bits'),c.get('fits_centered_goldilocks')])
    print('nodes',len(candidates),'validation failures',len(failures),flush=True)
if __name__=='__main__': main()
