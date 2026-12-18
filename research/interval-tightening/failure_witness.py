#!/usr/bin/env python3
"""Certify the retained zero-epsilon offline NumPy mismatch, not a kernel bound."""
import argparse, hashlib, json
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from bounds import exp_enclosure, rne, tight_interval

def fs(x): return f'{x.numerator}/{x.denominator}'
def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--index',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 with np.load(a.raw,allow_pickle=False) as z:
  xf=z['input_f32'][a.index]; yf=z['offline_numpy_exp_f32'][a.index]; coords=z['coordinates'][a.index].tolist()
  x=F.from_float(float(xf)); y=F.from_float(float(yf)); xb=int(np.asarray(xf).view(np.uint32)); yb=int(np.asarray(yf).view(np.uint32))
 assert F(-192)<=x<=F(0)
 X=rne(256*x); Y=rne((1<<24)*y); lo,hi=exp_enclosure(x); reflo,refhi=rne((1<<24)*lo),rne((1<<24)*hi)
 l,u,bucket=tight_interval(X,256,1<<24,-192,0); el,eu,_=tight_interval(X,256,1<<24,-192,0,F(1,1<<24));el=max(0,el);eu=min(1<<24,eu)
 assert reflo==refhi and not l<=Y<=u and el<=Y<=eu
 r={'raw_sha256':hashlib.sha256(a.raw.read_bytes()).hexdigest(),'index':a.index,'coordinates':coords,'input_f32_bits':hex(xb),'output_numpy_f32_bits':hex(yb),'x':fs(x),'numpy_y':fs(y),'X':X,'Y':Y,'exact_exp_bounds':[fs(lo),fs(hi)],'exact_exp_rne_integer':reflo,'zero_interval':[l,u],'conditional_interval':[el,eu],'bucket':{'low':fs(bucket.low),'high':fs(bucket.high),'low_closed':bucket.low_closed,'high_closed':bucket.high_closed},'scope':'one offline reconstructed NumPy output; not a native Hint or global kernel bound'}
 with a.output.open('x') as f:json.dump(r,f,indent=2);f.write('\n')
if __name__=='__main__':main()
