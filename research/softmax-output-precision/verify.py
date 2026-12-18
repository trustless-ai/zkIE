#!/usr/bin/env python3
"""Cross-check full coverage, RNE boundary behavior, and prior 27/27 baselines."""
import csv,json,sys,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"softmax-mixed"))
from study import q,bounds,digest
from sweep_config import BITS, partition
prior=Path(sys.argv[1]);tables=Path(sys.argv[2]);runs=[Path(x) for x in sys.argv[3:]];old={}
with (prior/"records.csv").open() as f:
 for r in csv.DictReader(f):
  if r["config"] in ("27-27-18-27-27","27-27-20-27-27"):old[(r["case"],r["layer"],r["head"],r["config"].split("-")[2])]=r
counts=0;double=0;compared=0
for path in runs:
 assert not json.loads((path/"failures.json").read_text()); seen=set()
 with (path/"records.csv").open() as f:
  for r in csv.DictReader(f):
   key=tuple(r[k] for k in ("layer","head","lut_in","exp_bits","hint_bits"));assert key not in seen;seen.add(key);n=int(r["length"]);assert int(r["count"])==n*(n+1)//2;assert sum(json.loads(r["err_hist"]))==int(r["count"]);assert not any(int(r[x]) for x in ("upper_oob","cutoff_ref_mismatch","exp_ref_mismatch"));double+=int(r["double_count"])
   if r["exp_bits"]==r["hint_bits"]=="27":
    v=old[(r["case"],r["layer"],r["head"],r["lut_in"])];compared+=1
    for left,right in (("abs_sum","abs_sum"),("abs_max","abs_max"),("row_l1_max","row_l1_max"),("row_sum_max","row_sum_max"),("attn_max","attn_max")):
     assert math.isclose(float(r[left]),float(v[right]),rel_tol=1e-12,abs_tol=1e-18),(path,key,left,r[left],v[right])
    assert r["match"]==v["match"]
 assert len(seen)==24*288;counts+=len(seen)
meta=json.loads((tables/"results.json").read_text());rng=np.random.default_rng(4501)
for t in meta["actual"]:
 path=tables/t["file"];assert digest(path)==t["sha256"];a=np.load(path,mmap_mode="r");low,up=bounds(t["lut_in"],t["exp_bits"],27);idx=np.r_[0,len(a)-1,rng.integers(0,len(a),10000)];k=idx+low+1;expected=np.rint(np.exp(np.ldexp(k.astype(float),-t["lut_in"]))*2**t["exp_bits"]).astype(np.uint32);assert np.array_equal(a[idx],expected)
assert q(q(np.array([.6875]),2),1)[0]!=q(np.array([.6875]),1)[0]
for li in (18,20):
 for be in BITS:
  low,upper=bounds(li,be,27);ks=np.array([low-1,low,low+1,upper,upper+1]);z,inside,above=partition(ks,low,upper);assert z.tolist()==[True,True,False,False,False] and inside.tolist()==[False,False,True,True,False] and above.tolist()==[False,False,False,False,True]
print("PASS",counts,"case/layer/head/config records;",compared,"prior baseline matches;",double,"two-round differences;",len(meta["actual"]),"table sample/hash checks")
