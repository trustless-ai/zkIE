#!/usr/bin/env python3
"""Certify a point and allowed endpoint where 8/8 Hint beats a global baseline upper."""
import argparse,json,hashlib
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from bounds import exp_enclosure,rne,tight_interval

def fs(v): return f'{v.numerator}/{v.denominator}'
def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--index',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 with np.load(a.raw,allow_pickle=False) as d: x=F.from_float(float(d['input_f32'][a.index])); coords=d['coordinates'][a.index].tolist()
 assert F(-192) <= x <= F(0)
 q=rne(256*x); l,u,_=tight_interval(q,256,256,-192,0); lo,hi=exp_enclosure(x)
 def lower(y): return max(F(0),F(y,256)-hi,lo-F(y,256))
 y=max((l,u),key=lower); err=lower(y); baseline_upper=F(1,256)
 assert err>baseline_upper
 report={'scope':'continuous exact Exp with same original x; baseline fixed 8/8; no native kernel claim','index':a.index,'coordinates':coords,'x':fs(x),'X':q,'tight_output_range':[l,u],'chosen_allowed_integer':y,'exp_bounds':[fs(lo),fs(hi)],'hint_error_lower':fs(err),'hint_error_lower_decimal':float(err),'baseline_global_upper':fs(baseline_upper),'argument':'Baseline input RNE adds at most 1/512 using exp 1-Lipschitz; output RNE adds at most 1/512. This admitted endpoint has a larger certified error, so E_H > E_Q on the continuous domain.','qualification':'This disproves the inequality for this fixed same-precision model; not any float32 kernel or Softmax.'}
 with a.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
if __name__=='__main__':main()
