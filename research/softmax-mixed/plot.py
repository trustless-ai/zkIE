#!/usr/bin/env python3
"""Generate standalone SVG curves without third-party plotting packages."""
import json,math
from pathlib import Path
from study import bounds
out=Path(__file__).resolve().parent/"results";data=json.loads((out/"long-summary.json").read_text());bits=[12,14,16,18,20,22,24]
def plot(filename,title,series):
 vals=[v for _,_,vec in series for v in vec];lo=math.floor(math.log10(min(vals)));hi=math.ceil(math.log10(max(vals)));hi=max(lo+1,hi)
 X=lambda b:75+(b-12)*55;Y=lambda y:310-(math.log10(y)-lo)*250/(hi-lo)
 s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="400"><rect width="100%" height="100%" fill="white"/><text x="75" y="25" font-family="sans-serif">{title}</text><path d="M75 60 V310 H735" stroke="black" fill="none"/>']
 for y in range(lo,hi+1):s.append(f'<text x="4" y="{Y(10**y)+4:.1f}" font-size="11">1e{y}</text><path d="M75 {Y(10**y):.1f} H735" stroke="#ddd"/>')
 for b in bits:s.append(f'<text x="{X(b)-6}" y="330" font-size="12">{b}</text>')
 for n,(name,color,vec) in enumerate(series):
  p=" ".join(f"{X(b)},{Y(v):.1f}" for b,v in zip(bits,vec));s.append(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="2"/><text x="{80+n*150}" y="370" fill="{color}" font-size="12">{name}</text>')
 s.append('<text x="75" y="350" font-size="12">EXP input fraction bits</text></svg>');(out/filename).write_text("\n".join(s))
for metric in ("mean","row_l1_max"):
 series=[]
 for j,(n,l) in enumerate(((512,0),(512,1),(1024,0),(1024,1))):
  rows=[data[f"27-27-{b}-27-27|{l}|{n}"] for b in bits]; vec=[r["abs_sum"]/r["count"] if metric=="mean" else r[metric] for r in rows];series.append((f"N={n} layer {l}",["#175f87","#cf5a20","#7932a0","#318850"][j],vec))
 plot(metric+".svg", "Probability mean error" if metric=="mean" else "Maximum row L1",series)
plot("table-cost.svg","Calculated reduced table entries",[("entries","#175f87",[bounds(b,27,27)[1]-bounds(b,27,27)[0] for b in bits])])
