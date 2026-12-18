#!/usr/bin/env python3
"""Checked-range centered Goldilocks sufficient bounds; no proof is implemented."""
import argparse,json,math
from pathlib import Path
P=2**64-2**32+1; LIMIT=P//2
p=argparse.ArgumentParser();p.add_argument('frozen',type=Path);p.add_argument('out',type=Path);p.add_argument('vbounds',type=Path);a=p.parse_args();cfg=json.loads(a.frozen.read_text());hist=json.loads((a.out/'histograms.json').read_text())['data'];v=json.loads(a.vbounds.read_text()); rows=[]
for split in ['calibration','validation']:
 for l in range(2):
  vb=v[f'{split}|{l}']; bv=vb['max_fractional_bits'];VI=math.ceil(math.ldexp(vb['max_abs'],bv))+1
  for c in cfg['configurations']:
   b=c['bits']
   if b is None:continue
   g=hist[f'{split}|{l}|{c["id"]}']; common=max(b['x'],b['c'],b['lut_in']); xi=math.ceil(math.ldexp(g['max_input_abs']+math.ldexp(1.,-b['x']-1),common))+1;ci=math.ceil(math.ldexp(g['max_c_abs'],common))+1;sub=xi+ci; expi=math.ceil(math.ldexp(g['max_exp'],b['lut_out']))+1; expsum=256*expi
   # Add a unit for each rounding and use exp maximum before output quantization.
   pi=math.ceil(math.ldexp(g['max_exp']+math.ldexp(1.,-b['lut_out'])+math.ldexp(1.,-b['out']),b['out']))+1;prod=pi*VI;acc=256*prod
   rows.append({'split':split,'layer':l,'config':c['id'],'value_fraction_bits':bv,'max_sequence_length_assumed':256,'common_subtraction_scale_bits':common,'x_integer_bound':str(xi),'c_integer_bound':str(ci),'sub_integer_bound':str(sub),'exp_integer_bound':str(expi),'exp_row_sum_bound':str(expsum),'probability_integer_bound':str(pi),'v_integer_bound':str(VI),'product_bound':str(prod),'attention_accumulator_bound':str(acc),'x_and_c_and_sub_fit_centered':max(xi,ci,sub)<LIMIT,'exp_and_sum_fit_centered':max(expi,expsum)<LIMIT,'prob_v_product_fit_centered':prod<LIMIT,'attention_accumulator_fit_centered':acc<LIMIT,'meaning':'sample-derived sufficient absolute envelope; enforce all input/value/length bounds, scale conversions, signedness and rounding; any failed envelope is inconclusive, and no field proof or universal input guarantee is supplied'})
(a.out/'goldilocks-capacity.json').write_text(json.dumps({'modulus':str(P),'centered_abs_bound_exclusive':str(LIMIT),'rows':rows,'value_bound_source':'same-forward measured V, by split; validation bounds are observations, not frozen deployment constants'},indent=2)+'\n');print('capacity rows',len(rows))
