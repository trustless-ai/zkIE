#!/usr/bin/env python3
"""Empirical (not global) centered Goldilocks and table capacity estimates."""
import argparse,json,math
from pathlib import Path
P=2**64-2**32+1
p=argparse.ArgumentParser();p.add_argument('native',type=Path);p.add_argument('reconstructed',type=Path);a=p.parse_args()
n=json.loads((a.native/'statistics.json').read_text())['calibration']; w=json.loads((a.native/'weights.json').read_text()); r=json.loads((a.reconstructed/'statistics.json').read_text())['calibration']
def mag(stat):
 b=stat['frac_summary']['max']; m=max(abs(stat['min']),abs(stat['max'])); return b,math.ceil(math.ldexp(m,b))
rows=[]
for layer in range(2):
 for desc,node,weight,terms in [('QKV projection',f'layer{layer}.attn.c_attn.input',f'h.{layer}.attn.c_attn.weight',768),('attention output projection',f'layer{layer}.attn.c_proj.input',f'h.{layer}.attn.c_proj.weight',768),('MLP expansion',f'layer{layer}.mlp.c_fc.input',f'h.{layer}.mlp.c_fc.weight',768),('MLP projection',f'layer{layer}.mlp.c_proj.input',f'h.{layer}.mlp.c_proj.weight',3072)]:
  fb,x=mag(n[node]); fw,y=mag(w[weight]); product=x*y; total=terms*product
  rows.append({'layer':layer,'relation':desc,'terms':terms,'input_fraction_bits':fb,'weight_fraction_bits':fw,'input_bound':str(x),'weight_bound':str(y),'max_single_product_bound':str(product),'max_sum_abs_bound':str(total),'single_product_fits_centered':product<P//2,'sum_fits_centered':total<P//2,'provenance':'conservative product of independent observed maxima, not a global input guarantee'})
 for desc,u,v,terms in [('QK dot product',f'layer{layer}.attn.c_attn.q',f'layer{layer}.attn.c_attn.k',64),('attention times V',f'layer{layer}.softmax.output',f'layer{layer}.attn.c_attn.v',256)]:
  fu,x=mag(n[u]); fv,y=mag(n[v]); rows.append({'layer':layer,'relation':desc,'terms':terms,'input_fraction_bits':fu,'weight_fraction_bits':fv,'input_bound':str(x),'weight_bound':str(y),'max_single_product_bound':str(x*y),'max_sum_abs_bound':str(terms*x*y),'single_product_fits_centered':x*y<P//2,'sum_fits_centered':terms*x*y<P//2,'provenance':'conservative independent maxima; 256 terms is the longest sampled length, not a global limit'})
look=[]
for l in range(2):
 s=r[f'layer{l}.reconstructed.softmax.sub.valid']; b=s['frac_summary']['max']; lower=math.floor(math.ldexp(s['min'],b)); upper=math.ceil(math.ldexp(s['max'],b)); entries=upper-lower+1
 look.append({'layer':l,'source':'offline reconstructed softmax sub, calibration only','fraction_bits':b,'observed_min':s['min'],'observed_max':s['max'],'uniform_grid_entries':str(entries),'bytes_8_per_entry':str(entries*8),'bytes_16_per_entry':str(entries*16),'cost_type':'estimate only, no table built or commitment measured'})
(a.native/'capacity.json').write_text(json.dumps({'goldilocks_modulus':str(P),'centered_abs_limit_exclusive':str(P//2),'relations':rows,'lookup_estimates':look},indent=2)+'\n')
for x in rows: print(x['layer'],x['relation'],'product fits',x['single_product_fits_centered'],'sum fits',x['sum_fits_centered'])
for x in look: print('lookup',x['layer'],'bits',x['fraction_bits'],'entries',x['uniform_grid_entries'])
