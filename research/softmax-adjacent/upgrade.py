#!/usr/bin/env python3
"""Upgrade detected near-half cases to two arbitrary precisions, retain all outcomes."""
import argparse,json
from pathlib import Path
import numpy as np,mpmath as mp
p=argparse.ArgumentParser();p.add_argument("--capture",type=Path,required=True);p.add_argument("--run",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();m=json.loads((a.capture/"manifest.json").read_text());cases={c["name"]:c for c in m["cases"] if c["split"]=="validation"}; entries=[json.loads(x) for x in (a.run/"unresolved.jsonl").read_text().splitlines()];cache={};results=[]
def eval_row(vals,col,b,dps):
 with mp.workdps(dps):
  row=[mp.mpf(float(x)) for x in vals];mx=max(row);ex=[mp.exp(z-mx) for z in row];p=ex[col]/mp.fsum(ex);v=p*2**b;k=mp.floor(v);r=v-k;rounded=int(k+(r>mp.mpf("0.5") or (r==mp.mpf("0.5") and int(k)%2==1)));return rounded,mp.nstr(abs(r-mp.mpf("0.5")),25)
for entry in entries:
 key=(entry["case"],entry["layer"],entry["head"],entry["row"])
 if key not in cache:
  with np.load(a.capture/cases[key[0]]["path"]) as d:
   row=d[f"layer{key[1]}.softmax.input"][0,key[2],key[3],:key[3]+1].astype(np.float64)
  cache[key]=(row,np.ldexp(np.rint(np.ldexp(row,27)),-27))
 item=dict(entry);item["checks"]={}
 for typ,idx in (("B",1),("C",0)):
  if not entry[typ+"_near"]:continue
  z1,d1=eval_row(cache[key][idx],entry["col"],entry["bits"],70);z2,d2=eval_row(cache[key][idx],entry["col"],entry["bits"],110);orig=int(np.rint(np.longdouble(entry[typ+"_scaled"])));item["checks"][typ]={"dps70":z1,"dps110":z2,"original_longdouble":orig,"gap70":d1,"gap110":d2,"agrees":z1==z2==orig,"certified":False}
 results.append(item)
a.out.write_text("".join(json.dumps(x)+"\n" for x in results));bad=sum(1 for x in results for v in x["checks"].values() if not v["agrees"]);print("near records",len(results),"precision-disagreements",bad,"not formal intervals")
