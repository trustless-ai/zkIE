#!/usr/bin/env python3
"""Offline estimates only; never equate reconstructed intermediates with native hints."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import argparse,hashlib,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('output',type=Path); a=p.parse_args(); a.output.mkdir(exist_ok=False)
m=json.loads((a.root/'manifest.json').read_text()); cases=[]
for case in m['cases']:
 out={}
 with np.load(a.root/case['path']) as d:
  for l in range(2):
   tag=f'layer{l}'; n=d[f'{tag}.softmax.input'].shape[-1]; valid=np.tril(np.ones((n,n),bool)); score=d[f'{tag}.softmax.input']; masked=np.where(valid,score,-np.inf); mx=np.max(masked,axis=-1,keepdims=True); sub=masked-mx; exp=np.exp(sub); total=np.sum(exp,axis=-1,keepdims=True); direct=exp/total; recip=exp*(np.float32(1)/total)
   for k,v in [('softmax.max',mx),('softmax.sub.valid',sub[...,valid]),('softmax.exp.valid',exp[...,valid]),('softmax.sum',total),('softmax.divide.valid',direct[...,valid]),('softmax.reciprocal_multiply.valid',recip[...,valid])]: out[f'{tag}.reconstructed.{k}']=v
   q=d[f'{tag}.attn.c_attn.q'].reshape(1,n,12,64).transpose(0,2,1,3); k=d[f'{tag}.attn.c_attn.k'].reshape(1,n,12,64).transpose(0,2,1,3); s=q@np.swapaxes(k,-2,-1); out[f'{tag}.reconstructed.score.valid']=s[...,valid]; out[f'{tag}.reconstructed.scaled_score.valid']=(s/np.float32(8))[...,valid]
   for ln in ['ln1','ln2']:
    x=d[f'{tag}.{ln}.input']; mean=np.mean(x,axis=-1,keepdims=True); diff=x-mean; var=np.mean(diff*diff,axis=-1,keepdims=True); inv=np.float32(1)/np.sqrt(var+np.float32(1e-5));
    for nm,v in [('mean',mean),('centered',diff),('variance',var),('inverse_std',inv)]: out[f'{tag}.reconstructed.{ln}.{nm}']=v
  target=a.output/case['split']; target.mkdir(exist_ok=True); path=target/(case['name']+'.npz'); np.savez(path,**out); b=path.read_bytes(); cases.append({**case,'path':str(path.relative_to(a.output)),'sha256':hashlib.sha256(b).hexdigest(),'arrays':{k:list(v.shape) for k,v in out.items()}})
 print(case['split'],case['name'],flush=True)
m['cases']=cases; m['provenance']='OFFLINE NumPy reconstruction from captured boundaries, not native; reduction and reciprocal/division arithmetic order may differ'; (a.output/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
