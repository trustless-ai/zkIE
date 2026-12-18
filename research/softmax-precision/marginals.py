#!/usr/bin/env python3
import argparse,csv,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('frozen',type=Path);a=p.parse_args();r=json.loads((a.out/'summary.json').read_text());c=json.loads(a.frozen.read_text());lookup={(z['layer'],z['config']):z for z in r if z['split']=='validation' and z['dimension']=='total'};lo,hi=c['table_domain']; rows=[]
for l in range(2):
 for b0,b1 in zip(c['levels'],c['levels'][1:]):
  a0=lookup[(l,f'all_{b0}')];a1=lookup[(l,f'all_{b1}')];size0=8*((hi-lo)*(1<<b0)+1);size1=8*((hi-lo)*(1<<b1)+1)
  rows.append({'layer':l,'from_bits':b0,'to_bits':b1,'added_bits':b1-b0,'input_coverage_delta':a1['input_exact_rate']-a0['input_exact_rate'],'output_match_delta':a1['output_exact_match_rate']-a0['output_exact_match_rate'],'mean_abs_before':a0['mean_abs'],'mean_abs_after':a1['mean_abs'],'mean_abs_reduction':a0['mean_abs']-a1['mean_abs'],'max_abs_before':a0['abs_max'],'max_abs_after':a1['abs_max'],'row_l1_max_before':a0['row_l1_max'],'row_l1_max_after':a1['row_l1_max'],'attention_max_before':a0['attn_abs_max'],'attention_max_after':a1['attn_abs_max'],'table_byte_ratio':size1/size0,'note':'sample metrics; output match denominators change with output precision; table size estimated'})
with (a.out/'marginals.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
