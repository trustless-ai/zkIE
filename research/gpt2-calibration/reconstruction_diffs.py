#!/usr/bin/env python3
"""Compare native probability boundary with two distinct offline normalizations."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('native',type=Path); p.add_argument('recon',type=Path); p.add_argument('out',type=Path); a=p.parse_args(); m=json.loads((a.native/'manifest.json').read_text()); totals={}; failures=[]
for case in m['cases']:
 with np.load(a.native/case['path']) as d, np.load(a.recon/case['path']) as q:
  for l in range(2):
   node=f'layer{l}'; actual=d[f'{node}.softmax.output']; n=actual.shape[-1]; valid=np.tril(np.ones((n,n),bool)); actual=actual[...,valid]
   direct=q[f'{node}.reconstructed.softmax.divide.valid']; recip=q[f'{node}.reconstructed.softmax.reciprocal_multiply.valid'];
   for label,ref in [('division',direct),('reciprocal_multiply',recip)]:
    key=case['split']+'.'+node+'.'+label; z=totals.setdefault(key,{'count':0,'bit_equal':0,'max_abs_diff':0.}); unequal=actual.view(np.uint32)!=ref.view(np.uint32); z['count']+=int(actual.size); z['bit_equal']+=int((~unequal).sum()); z['max_abs_diff']=max(z['max_abs_diff'],float(np.abs(actual.astype(np.float64)-ref.astype(np.float64)).max()))
    if np.any(unequal):
     i=int(np.flatnonzero(unequal)[0]); failures.append({'case':case['name'],'split':case['split'],'layer':l,'method':label,'valid_flat_index':i,'native':float(actual.reshape(-1)[i]),'reconstructed':float(ref.reshape(-1)[i])})
a.out.write_text(json.dumps({'totals':totals,'first_mismatch_per_case':failures,'note':'reference is offline NumPy; differences do not identify native kernel internals'},indent=2)+'\n')
