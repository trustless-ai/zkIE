#!/usr/bin/env python3
"""Validate captured file hashes, split separation, softmax shape and causal mask."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import argparse,hashlib,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();m=json.loads((a.root/'manifest.json').read_text());sets={'calibration':set(),'validation':set()}
for case in m['cases']:
 token=tuple(case['tokens']); sets[case['split']].add(token); path=a.root/case['path']; h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
 assert h.hexdigest()==case['sha256'],case['path']
 with np.load(path) as d:
  assert set(d.files)==set(case['arrays'])
  for l in range(2):
   x=d[f'layer{l}.softmax.input']; y=d[f'layer{l}.softmax.output']; n=case['length']; valid=np.tril(np.ones((n,n),bool))
   assert x.shape==y.shape==(1,12,n,n) and x.dtype==y.dtype==np.float32
   assert np.isfinite(x[...,valid]).all() and np.isfinite(y).all() and np.allclose(y.sum(axis=-1),1,rtol=1e-5,atol=1e-6)
   assert np.all((x[...,~valid]<-1e20)|np.isneginf(x[...,~valid])) and np.all(y[...,~valid]==0)
assert not sets['calibration']&sets['validation']
assert len(sets['calibration'])==len([c for c in m['cases'] if c['split']=='calibration'])
assert len(sets['validation'])==len([c for c in m['cases'] if c['split']=='validation'])
print('PASS hashes, per-split uniqueness/disjointness, both layer masks and native softmax row sums;',len(m['cases']),'cases')
