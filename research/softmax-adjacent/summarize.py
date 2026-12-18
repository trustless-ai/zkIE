#!/usr/bin/env python3
import argparse,csv,json
from pathlib import Path
from collections import defaultdict
p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("runs",nargs="+",type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
sums="count ab_eq ab_plus ab_minus ab_far bc_eq bc_plus bc_minus bc_far ac_eq ac_plus ac_minus ac_far ab_row_pass bc_row_pass ac_row_pass unresolved_entries rows center_exact_sum center_exact_possible honest_exact_sum".split();maxs="ab_maxjump bc_maxjump ac_maxjump honest_sum_max center_sum_max center_max_abs center_l1_max center_attn_max allowed_l1_max allowed_attn_upper_max".split();g=defaultdict(lambda:{**{k:0 for k in sums},**{k:0 for k in maxs},"mean_abs_weighted_sum":0.,"heads":0});allrows=[]
for path in a.runs:
 seen=set()
 with (path/"records.csv").open() as f:
  for r in csv.DictReader(f):
   key=(r["case"],r["layer"],r["head"],r["bits"]);assert key not in seen;seen.add(key);n=int(r["length"]);assert int(r["count"])==n*(n+1)//2
   for prefix in ("ab","bc","ac"):assert sum(int(r[prefix+"_"+k]) for k in ("eq","plus","minus","far"))==int(r["count"])
   v=g["|".join(r[k] for k in ("split","length","layer","bits"))]
   for k in sums:v[k]+=int(r[k])
   for k in maxs:v[k]=max(v[k],float(r[k]))
   v["mean_abs_weighted_sum"]+=float(r["center_mean_abs"])*int(r["count"]);v["heads"]+=1;allrows.append(r)
 assert len(seen)==24*21,(path,len(seen))
with (a.out/"heads.csv").open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(allrows[0]),lineterminator="\n");w.writeheader();w.writerows(allrows)
(a.out/"aggregate.json").write_text(json.dumps(g,indent=2,sort_keys=True)+"\n");print("PASS",len(allrows),"case/layer/head/bit records",len(g),"aggregates")
