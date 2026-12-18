#!/usr/bin/env python3
"""Calibration-only precision selection; run before examining validation tensors."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import argparse, hashlib, importlib.util, json, math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('native',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
spec=importlib.util.spec_from_file_location('old_analyze',Path(__file__).resolve().parent.parent/'gpt2-calibration'/'analyze.py'); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
manifest=json.loads((a.native/'manifest.json').read_text()); hist=np.zeros(150,dtype=np.int64); hist_layer={0:np.zeros(150,dtype=np.int64),1:np.zeros(150,dtype=np.int64)}; rmin=0.; count=0; sets=set()
for case in manifest['cases']:
 if case['split']!='calibration':continue
 sets.add(tuple(case['tokens'])); path=a.native/case['path']; assert hashlib.sha256(path.read_bytes()).hexdigest()==case['sha256']
 with np.load(path) as d:
  for l in range(2):
   x=d[f'layer{l}.softmax.input']; n=x.shape[-1]; mask=np.tril(np.ones((n,n),bool)); valid=x[...,mask]; assert np.isfinite(valid).all(); h=np.bincount(m.frac_bits(valid).reshape(-1),minlength=150);hist+=h;hist_layer[l]+=h;count+=valid.size
   x64=np.where(mask,x,-np.inf).astype(np.float64); mx=np.max(x64,axis=-1,keepdims=True); C=mx+np.log(np.exp(x64-mx).sum(axis=-1,keepdims=True)); rmin=min(rmin,float((x64-C)[...,mask].min()))
cum=np.cumsum(hist); qs=[.90,.95,.99,.999,.9999,1.]; perc={str(q):int(np.searchsorted(cum,math.ceil(q*count),side='left')) for q in qs}; levels=sorted(set([4,8,12,16]+list(perc.values())))
# Candidate table input domain is a calibration range, with a mathematically explicit
# rounding margin for this experiment, not a claim about any future input.
# The runtime must count and retain every out-of-table element as a failure.
lower=math.floor(rmin)-2
configs=[]
for axis in ['x','c','lut_in','lut_out','out']:
 for b in levels:
  v={'x':40,'c':40,'lut_in':40,'lut_out':40,'out':40};v[axis]=b;configs.append({'id':f'{axis}_{b}','axis':axis,'bits':v})
# Coherent end-to-end candidates and an exact diagnostic baseline.
for b in levels: configs.append({'id':f'all_{b}','axis':'all','bits':dict.fromkeys(['x','c','lut_in','lut_out','out'],b)})
configs.append({'id':'diagnostic_float64','axis':'diagnostic','bits':None})
result={'source':'native FP32 softmax input, calibration split only; both layers valid causal positions','count':int(count),'histogram':hist.tolist(),'by_layer_histogram':{str(k):v.tolist() for k,v in hist_layer.items()},'percentile_bits':perc,'levels':levels,'calibration_min_reconstructed_x_minus_C':rmin,'table_domain':[lower,1], 'domain_policy':'[-ceil observed magnitude - 2, 1] is an empirical finite deployment candidate with failure for any out-of-range value, not a global guarantee','rounding':'RNE ties-to-even','reference_bits':40,'reference_bits_note':'single-axis comparison control, not native exactness or a selected acceptable precision','configurations':configs,'calibration_case_ids':sorted(z['name'] for z in manifest['cases'] if z['split']=='calibration'),'calibration_sequences':len(sets),'frozen_before_new_validation_opened':True}
a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'valid_values':count,'percentile_bits':perc,'levels':levels,'table_domain':result['table_domain'],'configs':len(configs)}))
