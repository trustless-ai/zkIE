#!/usr/bin/env python3
import json,sys
from fractions import Fraction
from pathlib import Path
import numpy as np
from study import bounds,q
root=Path(sys.argv[1])
tables=Path(sys.argv[2])
frozen=json.loads(Path(sys.argv[3]).read_text())
configs=[v["config"] for v in frozen["chosen"].values()]; results=[]
def rne_frac(a):
 n,d=a.numerator,a.denominator;f=n//d;r=n-f*d
 return f+(2*r>d or (2*r==d and f%2!=0))
for cfg in configs:
 bx,bc,bi,be,bo=cfg;low,up=bounds(bi,be,bc);table=np.load(tables/(f"table_{bi}_27.npy"),mmap_mode="r")
 def lookup(k):
  if k<=low:return 0
  if k>up:raise ValueError("above table")
  return int(table[k-low-1])
 assert lookup(low-1)==lookup(low)==0 and lookup(low+1)>0
 assert lookup(up)>=0
 try:lookup(up+1);raise AssertionError("accepted upper outlier")
 except ValueError:pass
 # Raw-z midpoint into grid k, including exact even/odd tie direction.
 boundary=Fraction(2*low+1,2);assert rne_frac(boundary)==(low if low%2==0 else low+1)
 assert rne_frac(boundary-Fraction(1,100))==low and rne_frac(boundary+Fraction(1,100))==low+1
 for name,row,col in [("random_1_256",247,125),("random_2_256",247,116),("random_2_256",255,136)]:
  with np.load(root/"validation"/(name+".npz")) as d:
   x=d["layer0.softmax.input"][0,3,row,:row+1].astype(float);xq=q(x,bx);mx=xq.max();C=mx+np.log(np.exp(xq-mx).sum());cq=q(C,bc);z=xq[col]-cq;k=int(np.rint(np.ldexp(z,bi)));y=lookup(k);reference=int(np.rint(np.exp(np.ldexp(float(k),-bi))*2**be));assert y==reference
   results.append(dict(config=cfg,case=name,row=row,col=col,x=float(x[col]),reconstructed_raw_z=float(z),grid_k=k,grid_z=float(np.ldexp(float(k),-bi)),zero_cutoff=low,upper=up,integer_output=y,reference=reference,branch="zero" if k<=low else "table"))
Path(sys.argv[4]).write_text(json.dumps(results,indent=2)+"\n");print("boundary checks passed; prior outliers:",len(results))
