#!/usr/bin/env python3
"""Unrounded decomposition: observed native-vs-C and B-vs-C, not proof bounds."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import csv,json,sys
from pathlib import Path
import numpy as np
out=Path(sys.argv[1]);roots=[Path(x) for x in sys.argv[2:]];fields="split case length layer head count native_C_mean native_C_max input_BC_mean input_BC_max native_C_row_l1_max input_BC_row_l1_max native_C_attn_max".split()
with out.open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader()
 for split,root in zip(("prior","holdout"),roots):
  m=json.loads((root/"manifest.json").read_text())
  for case in m["cases"]:
   if case["split"]!="validation":continue
   n=case["length"];mask=np.tril(np.ones((n,n),bool))
   with np.load(root/case["path"]) as d:
    for l in (0,1):
     X=d[f"layer{l}.softmax.input"];P=d[f"layer{l}.softmax.output"];V=d[f"layer{l}.attn.c_attn.v"].reshape(1,n,12,64).transpose(0,2,1,3)
     for h in range(12):
      x=X[0,h].astype(float);p=P[0,h].astype(float);v=V[0,h].astype(float);xq=np.ldexp(np.rint(np.ldexp(x,27)),-27)
      def soft(z):
       z=np.where(mask,z,-np.inf).astype(np.longdouble);e=np.exp(z-z.max(axis=1,keepdims=True));return e/e.sum(axis=1,keepdims=True)
      B=soft(xq);C=soft(x);nc=np.abs(C-p);bc=np.abs(B-C);w.writerow(dict(split=split,case=case["name"],length=n,layer=l,head=h,count=int(mask.sum()),native_C_mean=float(nc[mask].mean()),native_C_max=float(nc.max()),input_BC_mean=float(bc[mask].mean()),input_BC_max=float(bc.max()),native_C_row_l1_max=float(nc.sum(axis=1).max()),input_BC_row_l1_max=float(bc.sum(axis=1).max()),native_C_attn_max=float(np.abs((C.astype(float)-p)@v).max())))
   f.flush();print(split,case["name"],flush=True)
