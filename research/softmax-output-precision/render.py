#!/usr/bin/env python3
"""Create compact report/plots from the complete per-head summary."""
import json,math,sys
from pathlib import Path
from collections import defaultdict
root=Path(sys.argv[1]);dest=Path(sys.argv[2]);dest.mkdir(parents=True,exist_ok=True)
s=json.loads((root/"summary.json").read_text());data=defaultdict(list)
for k,v in s.items():
 n,l,h,i,e,b=map(int,k.split("|"));data[n,i,e,b].append(v)
def metrics(n,i,e,b):
 a=data[n,i,e,b];count=sum(x["count"] for x in a);rows=sum(x["rows"] for x in a)
 return {"count":count,"mean":sum(x["abs_sum"] for x in a)/count,"max":max(x["abs_max"] for x in a),"l1":max(x["row_l1_max"] for x in a),"rowsum":max(x["row_sum_max"] for x in a),"attn":max(x["attn_max"] for x in a),"match":sum(x["match"] for x in a)/count,"newzero":sum(x["final_new_zeros"] for x in a)/count,"lost":sum(x["final_lost_mass"] for x in a),"lost_per_row":sum(x["final_lost_mass"] for x in a)/rows,"double":sum(x["double_count"] for x in a)}
bits=[12,14,16,18,20,21,22,23,24,25,26,27]
def curve(name,title,metric):
 series=[(f"input {i}, "+("EXP=Hint" if mode==0 else "EXP=27"),["#175f87","#ce5b24","#7932a0","#318850"][j],[metrics(1024,i,b if mode==0 else 27,b)[metric] for b in bits]) for j,(i,mode) in enumerate(((18,0),(20,0),(18,1),(20,1)))]
 values=[x for _,_,v in series for x in v if x>0];lo=math.floor(math.log10(min(values)));hi=max(lo+1,math.ceil(math.log10(max(values))));X=lambda b:70+(b-12)*42;Y=lambda v:300-(math.log10(max(v,10**lo))-lo)*240/(hi-lo)
 s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="390"><rect width="100%" height="100%" fill="white"/><text x="70" y="24" font-family="sans-serif">{title}</text><path d="M70 60 V300 H710" stroke="black" fill="none"/>']
 for y in range(lo,hi+1):s.append(f'<text x="2" y="{Y(10**y)+4:.1f}" font-size="11">1e{y}</text><path d="M70 {Y(10**y):.1f} H710" stroke="#ddd"/>')
 for b in bits:s.append(f'<text x="{X(b)-7}" y="320" font-size="10">{b}</text>')
 for j,(label,color,vec) in enumerate(series):
  points=" ".join(f"{X(b)},{Y(v):.1f}" for b,v in zip(bits,vec));s.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/><text x="{70+(j%2)*280}" y="{355+(j//2)*16}" fill="{color}" font-size="11">{label}</text>')
 s.append('<text x="70" y="337" font-size="12">final Hint fraction bits</text></svg>');(dest/name).write_text("\n".join(s))
curve("mean-error.svg","1024: mean absolute probability error","mean");curve("row-l1.svg","1024: maximum row L1","l1");curve("lost-mass.svg","1024: newly zeroed native probability mass per row","lost_per_row")
# 20-24 pair matrix, same input precision, shows real joint effects.
s0=['<svg xmlns="http://www.w3.org/2000/svg" width="600" height="400"><rect width="100%" height="100%" fill="white"/><text x="15" y="24" font-family="sans-serif">1024 / input 18: max row L1; EXP bits rows, Hint bits columns</text>']
for row,e in enumerate(range(20,25)):
 for col,b in enumerate(range(20,25)):
  val=metrics(1024,18,e,b)["l1"];x=90+col*95;y=70+row*56; shade=max(100,min(245,int(245-40*(math.log10(val)+6))));s0.append(f'<rect x="{x}" y="{y}" width="90" height="50" fill="rgb(255,{shade},{shade})"/><text x="{x+8}" y="{y+30}" font-size="12">{val:.2g}</text>')
for b in range(20,25):s0.append(f'<text x="{125+(b-20)*95}" y="60" font-size="12">{b}</text><text x="60" y="{100+(b-20)*56}" font-size="12">{b}</text>')
s0.append("</svg>");(dest/"joint-heatmap.svg").write_text("\n".join(s0))
# Export exact aggregated numbers for report table and machine consumption.
agg={"|".join(map(str,k)):metrics(*k) for k in data};(dest/"aggregate.json").write_text(json.dumps(agg,indent=2,sort_keys=True)+"\n")
