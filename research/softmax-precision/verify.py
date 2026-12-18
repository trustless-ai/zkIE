#!/usr/bin/env python3
"""Check exhaustive coverage, arithmetic invariants and split/config provenance."""
import argparse,csv,json,math
from collections import Counter
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('frozen',type=Path);a=p.parse_args();cfg=json.loads(a.frozen.read_text());names={x['id'] for x in cfg['configurations']};counts=Counter();total=0
with (a.out/'case-heads.csv').open(newline='') as f:
 for r in csv.DictReader(f):
  n=int(r['length']); v=int(r['valid_count']);assert v==n*(n+1)//2,(r['case'],v,n);assert r['config'] in names;assert int(r['rows'])==n
  for k in ['input_exact','input_tail_count','output_match','renorm_output_match','out_of_table','quantized_zero_count','lut_relation_float64_equal_count']: assert 0<=int(r[k])<=v,(k,r)
  assert int(r['input_exact'])+int(r['input_tail_count'])==v
  for k in ['abs_sum','abs_max','prequant_abs_sum','prequant_row_sum_abs_sum','renorm_abs_sum','renorm_row_sum_abs_sum','row_l1_sum','row_sum_abs_sum','attn_abs_sum','attn_abs_max']: assert math.isfinite(float(r[k])) and float(r[k])>=0
  assert int(r['renorm_invalid_rows'])<=n;counts[(r['split'],r['config'])]+=1;total+=1
for split in ['calibration','validation']:
 for name in names:assert counts[(split,name)]==75*2*12,(split,name,counts[(split,name)])
p=json.loads((a.out/'provenance.json').read_text());assert p['configuration_count']==len(names)
# At the maximum observed calibration input precision, input conversion is lossless.
maxb=cfg['percentile_bits']['1.0']
with (a.out/'case-heads.csv').open(newline='') as f:
 for r in csv.DictReader(f):
  if r['split']=='calibration' and r['config']==f'x_{maxb}':assert int(r['input_exact'])==int(r['valid_count'])
print('PASS',total,'case/head/config records; all causal-valid entries counted, both splits complete, numeric invariants and calibrated lossless max')
