#!/usr/bin/env python3
"""Aggregate exhaustive case/head records; no case or element subsampling."""
import argparse,csv,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('frozen',type=Path);p.add_argument('tables',type=Path);a=p.parse_args();cfg=json.loads(a.frozen.read_text());h=json.loads((a.out/'histograms.json').read_text()); measured={t['input_fraction_bits']:t for t in json.loads((a.tables/'tables.json').read_text())};
add=['valid_count','input_exact','input_tail_count','tail_error_sum','nontail_error_sum','output_match','abs_sum','prequant_abs_sum','prequant_row_sum_abs_sum','renorm_abs_sum','renorm_row_sum_abs_sum','renorm_output_match','row_l1_sum','row_sum_abs_sum','row_sum_exact_count','lut_relation_float64_equal_count','rows','renorm_invalid_rows','renorm_row_l1_sum','attn_abs_sum','attn_values','out_of_table','quantized_zero_count']; mx=['input_tail_abs_max','abs_max','prequant_abs_max','prequant_row_sum_abs_max','renorm_abs_max','renorm_row_sum_abs_max','row_l1_max','row_sum_abs_max','attn_abs_max'];groups={}
with (a.out/'case-heads.csv').open(newline='') as f:
 for r in csv.DictReader(f):
  for dim,value in [('total','all'),('length',r['length']),('head',r['head'])]:
   k=(r['split'],r['layer'],r['config'],dim,value); g=groups.setdefault(k,{**{z:0 for z in add+mx},'head_case_records':0});g['head_case_records']+=1
   for z in add:g[z]+=float(r[z])
   for z in mx:g[z]=max(g[z],float(r[z]))
rows=[]
for (split,layer,conf,dim,value),g in sorted(groups.items()):
 n=g['valid_count'];rs=g['rows']; rows.append({'split':split,'layer':int(layer),'config':conf,'dimension':dim,'value':value,**g,'input_exact_rate':g['input_exact']/n,'output_exact_match_rate':g['output_match']/n,'mean_abs':g['abs_sum']/n,'prequant_mean_abs':g['prequant_abs_sum']/n,'prequant_mean_row_sum_abs':g['prequant_row_sum_abs_sum']/rs,'renorm_mean_abs':g['renorm_abs_sum']/n,'renorm_mean_row_sum_abs':g['renorm_row_sum_abs_sum']/rs,'renorm_output_match_rate':g['renorm_output_match']/n,'mean_row_l1':g['row_l1_sum']/rs,'mean_row_sum_abs':g['row_sum_abs_sum']/rs,'mean_attention_abs':g['attn_abs_sum']/g['attn_values'],'row_sum_exact_rate':g['row_sum_exact_count']/rs,'normalization_relation_float64_rate':g['lut_relation_float64_equal_count']/n})
(a.out/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
with (a.out/'summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
# Cost is a simple contiguous full table over frozen domain, 8 bytes/int64 entry.
# Larger precision is estimated only; no claims about split tables or proofs.
lo,hi=cfg['table_domain'];cost=[]
for conf in cfg['configurations']:
 if conf['bits'] is None:continue
 bits=conf['bits'];b=bits['lut_in']; N=(hi-lo)*(1<<b)+1; entry={'config':conf['id'],'bits':bits,'grid_domain':[lo,hi],'entries':str(N),'estimated_bytes_at_8_per_entry':str(8*N),'observed_materialization':measured.get(b) if bits['lut_out']==40 else None,'note':'fixed grid; no static commitment or proof; lookup may be shared across layers'};cost.append(entry)
(a.out/'costs.json').write_text(json.dumps(cost,indent=2)+'\n')
# Histograms are exact counts in each reported power-of-two interval.
# Return upper bucket edge, not an exact sample quantile.
quant={}
for k,v in h['data'].items():
 hist=v['error_hist']; cumulative=np.cumsum(hist); total=int(cumulative[-1]); q={}
 for pctl in [.5,.9,.95,.99,.999,.9999]:
  i=int(np.searchsorted(cumulative,math.ceil(total*pctl),side='left')); q[str(pctl)]='infinite' if i>=len(h['error_edges']) else h['error_edges'][i]
 quant[k]={'value_count':total,'zero_errors':v['zero_errors'],'quantile_bucket_upper_bounds':q,'tail_magnitude_counts':v['tail_magnitude_counts'],'tail_error_by_magnitude':v['tail_error_by_magnitude'],'max_input_abs':v['max_input_abs'],'max_c_abs':v['max_c_abs'],'max_lut_arg_abs':v['max_lut_arg_abs'],'max_exp':v['max_exp']}
(a.out/'distribution-summary.json').write_text(json.dumps({'tail_magnitude_finite_edges':h['tail_magnitude_finite_edges'],'data':quant},indent=2)+'\n')
print('summary groups',len(rows),'configs',len(cost))
