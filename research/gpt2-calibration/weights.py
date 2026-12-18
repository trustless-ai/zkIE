#!/usr/bin/env python3
"""Chunked exact statistics of original static weights; no model quantization."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from safetensors import safe_open
from analyze import accumulate,fresh,finish
p=argparse.ArgumentParser(); p.add_argument('weights',type=Path); p.add_argument('output',type=Path); a=p.parse_args()
h=hashlib.sha256()
with a.weights.open('rb') as f:
 for block in iter(lambda:f.read(2**20),b''): h.update(block)
assert h.hexdigest()=='248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707'
result={}
with safe_open(a.weights,framework='np') as f:
 for k in f.keys():
  if not k.startswith(('h.0.','h.1.','wte.','wpe.')) or k.endswith('attn.bias'): continue
  x=f.get_tensor(k); stat=fresh()
  for chunk in np.array_split(x.reshape(-1),max(1,(x.size+999999)//1000000)): accumulate(stat,chunk)
  result[k]=finish(stat); print(k,x.shape,flush=True)
a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
