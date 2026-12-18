#!/usr/bin/env python3
"""Aggregate head records and power-of-two error histogram, retaining worst coordinates."""
import argparse,csv,json
from pathlib import Path
from collections import defaultdict
p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("inputs",nargs="+",type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
sums="count native_zeros exp_zeros exp_new_zeros exp_lost_mass final_zeros final_new_zeros final_lost_mass match abs_sum row_l1_sum row_sum_sum attn_sum attn_count exp_approx_sum hint_round_sum double_count double_abs_sum upper_oob cutoff_ref_mismatch exp_ref_mismatch".split();maxs="abs_max row_l1_max row_sum_max attn_max exp_approx_max hint_round_max double_abs_max".split();integers=set("count native_zeros exp_zeros exp_new_zeros final_zeros final_new_zeros match attn_count double_count upper_oob cutoff_ref_mismatch exp_ref_mismatch".split())
g=defaultdict(lambda:{**{k:0 for k in sums},**{k:0. for k in maxs},"hist":[0]*55,"heads":0,"rows":0,"worst":None})
for path in a.inputs:
 assert not json.loads((path/"failures.json").read_text());rows=0
 with (path/"records.csv").open() as f:
  for r in csv.DictReader(f):
   rows+=1;key="|".join(r[k] for k in ("length","layer","head","lut_in","exp_bits","hint_bits"));v=g[key]
   for k in sums:v[k]+=int(r[k]) if k in integers else float(r[k])
   for k in maxs:v[k]=max(v[k],float(r[k]))
   if v["worst"] is None or float(r["abs_max"])>v["worst"]["error"]:v["worst"]={"case":r["case"],"row":int(r["worst_row"]),"col":int(r["worst_col"]),"native":float(r["worst_native"]),"output":float(r["worst_out"]),"error":float(r["abs_max"])}
   v["hist"]=[x+y for x,y in zip(v["hist"],json.loads(r["err_hist"]))];v["heads"]+=1;v["rows"]+=int(r["length"])
 assert rows==24*288,(path,rows)
for key,v in g.items():
 assert v["count"]==sum(v["hist"]),key
 assert v["upper_oob"]==v["cutoff_ref_mismatch"]==v["exp_ref_mismatch"]==0,key
(a.out/"summary.json").write_text(json.dumps(g,indent=2,sort_keys=True)+"\n")
with (a.out/"summary.csv").open("w",newline="") as f:
 fields="length layer head lut_in exp_bits hint_bits valid_count native_probability_zero exp_new_zero exp_lost_mass final_new_zero final_lost_mass match_rate mean_abs max_abs mean_row_l1 max_row_l1 mean_row_sum max_row_sum mean_attn max_attn double_count mean_exp_grid_error mean_final_rescale_error".split();w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader()
 for key,v in sorted(g.items()):
  n,l,h,i,e,b=map(int,key.split("|"));w.writerow(dict(length=n,layer=l,head=h,lut_in=i,exp_bits=e,hint_bits=b,valid_count=v["count"],native_probability_zero=v["native_zeros"],exp_new_zero=v["exp_new_zeros"],exp_lost_mass=v["exp_lost_mass"],final_new_zero=v["final_new_zeros"],final_lost_mass=v["final_lost_mass"],match_rate=v["match"]/v["count"],mean_abs=v["abs_sum"]/v["count"],max_abs=v["abs_max"],mean_row_l1=v["row_l1_sum"]/v["rows"],max_row_l1=v["row_l1_max"],mean_row_sum=v["row_sum_sum"]/v["rows"],max_row_sum=v["row_sum_max"],mean_attn=v["attn_sum"]/v["attn_count"],max_attn=v["attn_max"],double_count=v["double_count"],mean_exp_grid_error=v["exp_approx_sum"]/v["count"],mean_final_rescale_error=v["hint_round_sum"]/v["count"]))
print("summaries",len(g),"configuration-length-layer-head cells")
