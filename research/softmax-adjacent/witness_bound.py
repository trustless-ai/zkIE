#!/usr/bin/env python3
"""Construct an alternative integer row only as an analytical lower-bound witness."""
import json,sys
from pathlib import Path
import numpy as np
capture=Path(sys.argv[1]);out=Path(sys.argv[2]);case=next(x for x in json.loads((capture/"manifest.json").read_text())["cases"] if x["name"]=="random_0_1024");b=22;scale=2**b;best=None
with np.load(capture/case["path"]) as d:
 for layer in (0,1):
  X=d[f"layer{layer}.softmax.input"];V=d[f"layer{layer}.attn.c_attn.v"].reshape(1,1024,12,64).transpose(0,2,1,3)
  for head in range(12):
   v=V[0,head].astype(float)
   for r in range(1,1024):
    x=X[0,head,r,:r+1].astype(float);xq=np.ldexp(np.rint(np.ldexp(x,27)),-27).astype(np.longdouble);e=np.exp(xq-xq.max());c=np.rint((e/e.sum())*scale).astype(np.int64)
    if c.sum()!=scale:continue
    plus=np.flatnonzero(c<scale);minus=np.flatnonzero(c>0)
    if not len(plus) or not len(minus):continue
    vp=v[plus];vm=v[minus]
    for channel in range(64):
     choices=((int(plus[np.argmax(vp[:,channel])]),int(minus[np.argmin(vm[:,channel])])),(int(plus[np.argmin(vp[:,channel])]),int(minus[np.argmax(vm[:,channel])])))
     for i,j in choices:
      if i==j:continue
      delta=abs(v[i,channel]-v[j,channel])/scale
      if best is None or delta>best["attn_change"]:best=dict(case=case["name"],layer=layer,head=head,row=r,bits=b,channel=channel,plus_index=i,minus_index=j,plus_center=int(c[i]),minus_center=int(c[j]),plus_V=float(v[i,channel]),minus_V=float(v[j,channel]),attn_change=float(delta),center_sum=int(c.sum()),witness_sum=int(c.sum()+1-1),provenance="analytical alternative on offline reconstructed center; not original Hint")
assert best and best["center_sum"]==best["witness_sum"]==scale
with np.load(capture/case["path"]) as d:
 l,h,r=best["layer"],best["head"],best["row"];x=d[f"layer{l}.softmax.input"][0,h,r,:r+1].astype(float);v=d[f"layer{l}.attn.c_attn.v"].reshape(1,1024,12,64).transpose(0,2,1,3)[0,h,:r+1].astype(float);xq=np.ldexp(np.rint(np.ldexp(x,27)),-27).astype(np.longdouble);e=np.exp(xq-xq.max());c=np.rint(e/e.sum()*scale).astype(np.int64);k=scale-int(c.sum());P=int((c<scale).sum());M=int((c>0).sum());cap=min(len(c),2*P-k,2*M+k);q=cap-((cap-k)&1);best["row_max_l1_integer"]=q;best["norm_attention_upper"]=float(q*np.max(np.abs(v))/scale);best["row_center_error_bound"]=float(q/scale)
out.write_text(json.dumps(best,indent=2)+"\n");print(json.dumps(best,indent=2))
