#!/usr/bin/env python3
"""Certify one explicit lower bound on fixed 8/8 baseline worst error."""
import argparse, json, hashlib
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from bounds import exp_enclosure, rne

def fs(x): return f'{x.numerator}/{x.denominator}'

def main():
 p=argparse.ArgumentParser(); p.add_argument('--raw',type=Path,required=True); p.add_argument('--index',type=int,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
 with np.load(a.raw,allow_pickle=False) as data:
  raw=data['input_f32']; x=F.from_float(float(raw[a.index])); coords=data['coordinates'][a.index].tolist()
 assert F(-192) <= x <= F(0)
 q=rne(256*x); qlo,qhi=exp_enclosure(F(q,256)); rlo,rhi=rne(256*qlo),rne(256*qhi)
 if rlo != rhi: raise ArithmeticError('baseline rounding ambiguous')
 base=F(rlo,256); lo,hi=exp_enclosure(x)
 if lo>base: lower=lo-base
 elif hi<base: lower=base-hi
 else: raise ArithmeticError('witness lower bound unresolved')
 rows=[]
 for b in range(8,21):
  for out in range(8,21):
   upper=F(1,1<<b)+F(1,1<<(out+1))
   rows.append({'b':b,'p':out,'delta_input_bits':b-8,'delta_output_bits':out-8,'hint_upper':fs(upper),'hint_upper_le_witness_lower':upper<=lower})
 passed=[z for z in rows if z['hint_upper_le_witness_lower']]; minimal=min(z['delta_input_bits']+z['delta_output_bits'] for z in passed)
 report={'scope':'continuous exact Exp, fixed 8/8 baseline, witness derived from saved offline x; no native kernel claim', 'index':a.index,'coordinates':coords,'x':fs(x),'baseline_x_integer':q,'baseline_y_integer':rlo,'reference_interval':[fs(lo),fs(hi)],'baseline_absolute_error_lower':fs(lower),'lower_decimal':float(lower),'search_max_bits':20,'certificate_minimum_added_bits':minimal,'minimum_candidates':[z for z in passed if z['delta_input_bits']+z['delta_output_bits']==minimal],'records':rows,'caution':'certified sufficient candidates only; not proof of true minimum or exact extrema'}
 with a.output.open('x') as f: json.dump(report,f,indent=2); f.write('\n')
if __name__=='__main__': main()
