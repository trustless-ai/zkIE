#!/usr/bin/env python3
import json,sys,math
from pathlib import Path
s=json.loads(Path(sys.argv[1]).read_text());out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True);bits=list(range(12,33));series=[]
for name,n,color in (("prior",1024,"#176b87"),("holdout",1024,"#d95b29")):
 vals=[]
 for b in bits:
  v=[s[f"{name}|{n}|{l}|{b}"] for l in (0,1)];vals.append(sum(x["ab_row_pass"] for x in v)/sum(x["rows"] for x in v))
 series.append((name,color,vals))
X=lambda b:70+(b-12)*31;Y=lambda v:300-240*v
z=['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="380"><rect width="100%" height="100%" fill="white"/><text x="70" y="25" font-family="sans-serif">1024-token: fraction of rows with all |A-B| ≤ 1</text><path d="M70 60 V300 H700" fill="none" stroke="black"/>']
for v in (0,.25,.5,.75,1):z.append(f'<text x="30" y="{Y(v)+4}">{v:.2f}</text><path d="M70 {Y(v)} H700" stroke="#ddd"/>')
for b in range(12,33,2):z.append(f'<text x="{X(b)-6}" y="320">{b}</text>')
for j,(name,color,vals) in enumerate(series):
 points=" ".join(f"{X(b)},{Y(v):.2f}" for b,v in zip(bits,vals));z.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/><text x="{100+j*240}" y="360" fill="{color}">{name}</text>')
z.append('<text x="70" y="340">output fraction bits</text></svg>');(out/"row-pass.svg").write_text("\n".join(z))
