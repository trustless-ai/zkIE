#!/usr/bin/env python3
"""Find actual signed fixed-point product exceeding centered Goldilocks range."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import argparse,json
from pathlib import Path
import numpy as np
from safetensors import safe_open
P=2**64-2**32+1
p=argparse.ArgumentParser(); p.add_argument('native',type=Path); p.add_argument('analysis',type=Path); p.add_argument('weights',type=Path); a=p.parse_args(); m=json.loads((a.native/'manifest.json').read_text()); c=json.loads((a.analysis/'candidates.json').read_text()); w=json.loads((a.analysis/'weights.json').read_text()); witnesses=[]
with safe_open(a.weights,framework='np') as f:
 for layer in range(2):
  for op in ['attn.c_attn','attn.c_proj','mlp.c_fc','mlp.c_proj']:
   node=f'layer{layer}.{op}.input'; weight=f'h.{layer}.{op}.weight'; W=f.get_tensor(weight); b=c[node]['fractional_bits']; bw=w[weight]['frac_summary']['max']; found=None
   for case in m['cases']:
    if case['split']!='calibration': continue
    with np.load(a.native/case['path']) as data: x=data[node].reshape(-1,W.shape[0]); idx=np.unravel_index(np.abs(x).argmax(),x.shape); k=int(idx[1]); j=int(np.abs(W[k]).argmax()); xv=float(x[idx]); wv=float(W[k,j]); xn,xd=xv.as_integer_ratio(); wn,wd=wv.as_integer_ratio(); assert (1<<b)%xd==0 and (1<<bw)%wd==0; xi=xn*((1<<b)//xd); wi=wn*((1<<bw)//wd); prod=xi*wi
    if abs(prod)>P//2:
     found={'layer':layer,'operation':op,'case':case['name'],'token_row':int(idx[0]),'feature':k,'output_column':j,'input_value':xv,'weight_value':wv,'input_fraction_bits':b,'weight_fraction_bits':bw,'input_integer':str(xi),'weight_integer':str(wi),'product_integer':str(prod),'centered_limit':str(P//2)}; break
   if found: witnesses.append(found)
(a.analysis/'product-witnesses.json').write_text(json.dumps(witnesses,indent=2)+'\n'); print('actual fixed-point product witnesses',len(witnesses))
