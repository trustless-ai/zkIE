#!/usr/bin/env python3
"""Empirical stage-wise RNE residuals; do not add individual maxima as observations."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import json,sys
from pathlib import Path
import numpy as np
from study import q,digest
root=Path(sys.argv[1]);output=Path(sys.argv[2]);m=json.loads((root/"manifest.json").read_text());configs=[(24,24,24,24,24),(27,27,27,27,27)]+[(27,27,i,27,27) for i in (20,18,14)];out={}
for c in m["cases"]:
 if c["split"]!="validation":continue
 p=root/c["path"];assert digest(p)==c["sha256"];n=c["length"];mask=np.tril(np.ones((n,n),bool))
 with np.load(p) as d:
  for l in range(2):
   for h in range(12):
    raw=d[f"layer{l}.softmax.input"][0,h].astype(float)
    for cfg in configs:
     bx,bc,bi,be,bo=cfg;X=q(raw,bx);x=np.where(mask,X,-np.inf);mx=x.max(axis=-1,keepdims=True);C=mx+np.log(np.exp(x-mx).sum(axis=-1,keepdims=True));Cq=q(C,bc);z=(x-Cq)[mask];zq=q(z,bi);ex=np.exp(zq);expq=q(ex,be);y=q(expq,bo)
     key=f"{n}|{l}|"+"-".join(map(str,cfg));o=out.setdefault(key,{"x":0.,"c":0.,"lut_input":0.,"lut_output":0.,"output":0.,"count":0})
     for name,v in (("x",np.abs(X[mask]-raw[mask])),("c",np.abs(C-Cq)),("lut_input",np.abs(z-zq)),("lut_output",np.abs(ex-expq)),("output",np.abs(expq-y))):o[name]=max(o[name],float(np.max(v)))
     o["count"]+=int(mask.sum())
output.write_text(json.dumps(out,indent=2)+"\n")
