#!/usr/bin/env python3
import csv,json,sys,hashlib
from pathlib import Path
from collections import defaultdict
from study import bounds

def summarize(path):
 a=defaultdict(lambda:dict(count=0,input_exact=0,match=0,abs_sum=0.,abs_max=0.,row_l1_max=0.,row_sum_max=0.,attn_sum=0.,attn_count=0,attn_max=0.,zeros=0,cutoff_count=0,upper_failure=0,mismatches=0,x_abs_max=0.,c_abs_max=0.,z_abs_max=0.,v_abs_max=0.,heads=0,p9999_head_max=0.,worst=None))
 with (path/"records.csv").open() as f:
  for r in csv.DictReader(f):
   for l in (r["length"],"all"):
    key=(r["config"],r["layer"],l);v=a[key]
    for k in ("count","input_exact","match","attn_count","zeros","cutoff_count","upper_failure","mismatches"):v[k]+=int(r.get(k,0))
    for k in ("abs_sum","attn_sum"):v[k]+=float(r[k])
    for k in ("row_l1_max","row_sum_max","attn_max","x_abs_max","c_abs_max","z_abs_max","v_abs_max"):v[k]=max(v[k],float(r[k]))
    v["p9999_head_max"]=max(v["p9999_head_max"],float(r["p9999"]))
    if float(r["abs_max"])>v["abs_max"]:v["abs_max"]=float(r["abs_max"]);v["worst"]={k:r[k] for k in ("case","head","worst_row","worst_col","worst_x","worst_p","worst_out")}
    v["heads"]+=1
 return {"|".join(k):v for k,v in a.items()}

if __name__=="__main__":
 path=Path(sys.argv[1]);s=summarize(path);(path/"summary.json").write_text(json.dumps(s,indent=2)+"\n")
 if len(sys.argv)>2 and sys.argv[2]=="freeze":
  configs=json.loads((path/"configs.json").read_text()); ref=sum(s["27-27-27-27-27|"+str(l)+"|all"]["abs_sum"] for l in (0,1)); candidates=[]
  for c in configs:
   key="-".join(map(str,c)); vals=[s[key+"|"+str(l)+"|all"] for l in (0,1)];err=sum(v["abs_sum"] for v in vals);low,up=bounds(c[2],c[3],c[1]); candidates.append(dict(config=c,calibration_error_ratio=err/ref,table_entries=up-low,upper_failure=sum(v["upper_failure"] for v in vals),mismatch=sum(v["mismatches"] for v in vals)))
  chosen={}
  for label,limit in (("high",2),("balanced",10),("low_cost",100)):
   eligible=[x for x in candidates if x["calibration_error_ratio"]<=limit and not x["upper_failure"] and not x["mismatch"]]
   chosen[label]=min(eligible,key=lambda x:(x["table_entries"],x["calibration_error_ratio"])) if eligible else None
  blob=dict(rule="smallest table with calibration summed absolute error at most 2, 10, or 100 times all-27, no upper failures or cutoff mismatches; tie-break lower error. Relative research thresholds are not application budgets",baseline="27-27-27-27-27",candidates=candidates,chosen=chosen,calibration_records_sha256=hashlib.sha256((path/"records.csv").read_bytes()).hexdigest())
  (path/"frozen-selection.json").write_text(json.dumps(blob,indent=2)+"\n");print(json.dumps(chosen,indent=2))
