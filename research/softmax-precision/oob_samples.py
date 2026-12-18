#!/usr/bin/env python3
"""Recompute and retain table-domain failures identified by exhaustive sweep."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import argparse,csv,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('frozen',type=Path);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--validation',type=Path,required=True);a=p.parse_args();frozen=json.loads(a.frozen.read_text()); configs={x['id']:x for x in frozen['configurations']}; manifests={k:json.loads((root/'manifest.json').read_text()) for k,root in [('calibration',a.calibration),('validation',a.validation)]}; roots={'calibration':a.calibration,'validation':a.validation}; bycase={s:{c['name']:c for c in m['cases'] if c['split']==s} for s,m in manifests.items()}; groups={}
with (a.out/'case-heads.csv').open(newline='') as f:
 for r in csv.DictReader(f):
  if int(r['out_of_table']):groups.setdefault((r['split'],r['case'],r['layer'],r['head']),[]).append((r['config'],int(r['out_of_table'])))
def q(x,b):return np.ldexp(np.rint(np.ldexp(x,b)),-b)
out=[]
for (split,case,layer,head),cfgs in groups.items():
 with np.load(roots[split]/bycase[split][case]['path']) as d:
  x=d[f'layer{layer}.softmax.input'][:,int(head):int(head)+1];n=x.shape[-1];valid=np.broadcast_to(np.tril(np.ones((n,n),bool)),x.shape);raw=x.astype(np.float64)
  for name,expected in cfgs:
   b=configs[name]['bits'];xq=raw if b is None else q(raw,b['x']);xq=np.where(valid,xq,-np.inf);mx=xq.max(axis=-1,keepdims=True);C=mx+np.log(np.exp(xq-mx).sum(axis=-1,keepdims=True));Cq=C if b is None else q(C,b['c']);z=xq-Cq;zin=z[valid] if b is None else q(z[valid],b['lut_in']);bad=(zin<frozen['table_domain'][0])|(zin>frozen['table_domain'][1]);assert int(bad.sum())==expected
   positions=np.argwhere(valid)
   for i in np.flatnonzero(bad):
    co=[int(v) for v in positions[i]]; value=x[tuple(co)];out.append({'split':split,'case':case,'layer':int(layer),'head':int(head),'config':name,'coordinate_within_head':co,'input_float32_bits':f'{value.view(np.uint32):08x}','input':float(value),'lut_input':float(zin[i]),'frozen_domain':frozen['table_domain']})
(a.out/'out-of-table-samples.json').write_text(json.dumps(out,indent=2)+'\n');print('out-of-table examples',len(out),'across',len(groups),'case/head groups')
