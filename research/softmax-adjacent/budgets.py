#!/usr/bin/env python3
"""Sufficient conditional bounds, not certified native bounds or necessary limits."""
import json,sys
from pathlib import Path
a=json.loads(Path(sys.argv[1]).read_text());out=[];N=1024;V=8;input_bound=2**-29
for eta in (0.,3e-7):
 for attn in (1e-3,1e-5,5e-3):
  vals=[]
  for b in range(12,33):
   item=input_bound+eta+1.5*2**(-b);ok=item<=1e-5 and N*item<=1e-3 and N*item<=1e-3 and N*V*item<=attn
   if ok:vals.append(b)
  ideal=[b for b in vals if b<=29];observed=[]
  for b in ideal:
   v=[a[f"holdout|1024|{l}|{b}"] for l in (0,1)]
   if sum(x["ab_far"] for x in v)==0:observed.append(b)
  out.append(dict(item_budget=1e-5,row_l1_budget=1e-3,row_sum_budget=1e-3,attention_budget=attn,N=N,assumed_abs_v=V,native_eta_hypothesis=eta,sufficient_budget_bits=vals,ideal_guarantee_intersection=ideal,holdout_zero_observed_failure_intersection=observed,semantics="sufficient upper bounds and one held-out sample screen; empty intersection does not prove absolute impossibility"))
Path(sys.argv[2]).write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))
