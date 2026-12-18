#!/usr/bin/env python3
"""Retain the coordinates and bit patterns that violate frozen candidates."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import argparse,json
from pathlib import Path
import numpy as np
from analyze import frac_bits
p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('analysis',type=Path); args=p.parse_args()
manifest=json.loads((args.root/'manifest.json').read_text()); cs=json.loads((args.analysis/'candidates.json').read_text()); rows=[]
for case in manifest['cases']:
 if case['split']!='validation': continue
 with np.load(args.root/case['path']) as data:
  for node,c in cs.items():
   name=node.removesuffix('.valid');
   if name not in data: continue
   x=data[name]; mask=np.ones(x.shape,dtype=bool)
   if node.endswith('.valid'):
    n=x.shape[-1]; mask &= np.broadcast_to(np.tril(np.ones((n,n),dtype=bool)),x.shape)
   mask &= np.isfinite(x); values=np.asarray(x[mask],dtype=np.float32); indices=np.flatnonzero(mask); bits=frac_bits(values); bad=(bits>c['fractional_bits'])|(np.abs(values.astype(np.float64))>c['observed_max_abs'])
   for i in np.flatnonzero(bad)[:8]:
    y=values[i]; rows.append({'case':case['name'],'node':node,'coordinate':[int(z) for z in np.unravel_index(int(indices[i]),x.shape)],'value':float(y),'float32_bits':f'{y.view(np.uint32):08x}','required_fraction_bits':int(bits[i]),'calibration_fraction_bits':c['fractional_bits'],'calibration_abs_bound':c['observed_max_abs']})
(args.analysis/'failure_samples.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n'); print('saved failure samples',len(rows))
