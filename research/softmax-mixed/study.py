#!/usr/bin/env python3
"""Offline numerical research; execute under a coordinator grant."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
import argparse,csv,hashlib,json,math,time
from pathlib import Path
from fractions import Fraction
import numpy as np

def ln2_bounds(n=80):
    s=sum((Fraction(2,(2*j+1)*3**(2*j+1)) for j in range(n)),Fraction())
    return s, s+Fraction(2, (2*n+1)*3**(2*n+1))*Fraction(9,8)

def bounds(bi,bo,bc):
    lo,hi=ln2_bounds(); a=-(bo+1)*(2**bi)*hi; b=-(bo+1)*(2**bi)*lo
    assert a.numerator//a.denominator==b.numerator//b.denominator
    zero=a.numerator//a.denominator
    # C >= max(Xq) before independent rounding; Cq >= C - 2^(-bc-1).
    # RNE grid k <= floor(2^(bi-bc-1) + 1/2), inclusive conservative.
    u=Fraction(2**max(0,bi-bc-1),2**max(0,bc+1-bi))+Fraction(1,2)
    return zero,u.numerator//u.denominator

def q(x,b): return np.ldexp(np.rint(np.ldexp(x,b)),-b)

def configs():
    a=[(24,24,24,24,24),(27,27,27,27,27)]
    a += [(27,27,i,27,27) for i in (12,14,16,18,20,22,24)]
    a += [(x,c,i,e,o) for x,c,e,o in ((24,24,24,24),(30,30,30,30),(24,30,27,24),(30,24,24,27),(27,27,20,20),(27,27,24,30)) for i in (12,16,20)]
    return list(dict.fromkeys(a))

def ident(t): return "-".join(map(str,t))
def digest(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for x in iter(lambda:f.read(2**20),b""):h.update(x)
    return h.hexdigest()

def main():
 p=argparse.ArgumentParser(); p.add_argument("--chosen",type=Path);p.add_argument("--tables",type=Path);p.add_argument("--root",type=Path,required=True); p.add_argument("--split",required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
 m=json.loads((a.root/"manifest.json").read_text()); cases=[x for x in m["cases"] if x["split"]==a.split]; cfg=configs(); cfg=([tuple(v["config"]) for v in json.loads(a.chosen.read_text())["chosen"].values()] if a.chosen else cfg); tables=({i:np.load(a.tables/("table_"+str(i)+"_27.npy"),mmap_mode="r") for i in (14,18,20)} if a.tables else {}); (a.out/"configs.json").write_text(json.dumps(cfg,indent=2)+"\n")
 fields="split case length layer head config count input_exact match abs_sum abs_max p50 p95 p99 p999 p9999 row_l1_max row_sum_max attn_sum attn_max attn_count zeros cutoff_count upper_failure mismatches x_abs_max c_abs_max z_abs_max v_abs_max worst_row worst_col worst_x worst_p worst_out".split()
 fh=(a.out/"records.csv").open("w",newline=""); w=csv.DictWriter(fh,fieldnames=fields);w.writeheader(); failures=[]
 for case in cases:
  path=a.root/case["path"]; assert digest(path)==case["sha256"]
  n=case["length"]; mask=np.tril(np.ones((n,n),dtype=bool))
  with np.load(path) as d:
   for layer in range(2):
    X=d[f"layer{layer}.softmax.input"]; P=d[f"layer{layer}.softmax.output"]; V=d[f"layer{layer}.attn.c_attn.v"].reshape(1,n,12,64).transpose(0,2,1,3)
    for h in range(12):
     raw=X[0,h].astype(np.float64); ref=P[0,h].astype(np.float64); v=V[0,h].astype(np.float64);assert np.all(ref[~mask]==0)
     for cfg0 in cfg:
      bx,bc,bi,be,bo=cfg0; low,upper=bounds(bi,be,bc)
      x=q(raw,bx); x=np.where(mask,x,-np.inf); mx=x.max(axis=-1,keepdims=True); C=mx+np.log(np.exp(x-mx).sum(axis=-1,keepdims=True)); cq=q(C,bc)
      z=x-cq; k=np.rint(np.ldexp(z[mask],bi)).astype(np.int64); bad=k>upper
      # Below cutoff is an explicitly checked zero branch. Above upper is an error,
      # never evaluated or clamped. In-range exp models an indexed deterministic LUT;
      # it is numerical emulation, not an actually materialized table.
      zero=k<=low; inside=(~zero)&(~bad); vals=np.zeros(k.shape); vals[inside]=(np.ldexp(tables[bi][k[inside]-(low+1)].astype(np.float64),-be) if tables and be==27 and bi in tables else q(np.exp(np.ldexp(k[inside].astype(np.float64),-bi)),be))
      reference=q(np.exp(np.ldexp(k.astype(np.float64),-bi)),be)
      mism=(vals!=reference)&(~bad)
      if np.any(bad) or np.any(mism): failures.append({"case":case["name"],"layer":layer,"head":h,"config":cfg0,"upper":int(bad.sum()),"mismatch":int(mism.sum()),"k":k[bad|mism][:32].tolist()})
      out=np.zeros_like(ref);out[mask]=q(vals,bo); err=np.abs(out-ref); e=err[mask]; outsum=np.abs(out.sum(axis=-1)-1); delta=np.abs((out-ref)@v); loc=np.unravel_index(int(np.argmax(err)),err.shape)
      w.writerow(dict(split=a.split,case=case["name"],length=n,layer=layer,head=h,config=ident(cfg0),count=int(mask.sum()),input_exact=int(np.count_nonzero(x[mask]==raw[mask])),match=int(np.count_nonzero(out[mask]==q(ref[mask],bo))),abs_sum=float(e.sum()),abs_max=float(e.max()),p50=float(np.quantile(e,.5)),p95=float(np.quantile(e,.95)),p99=float(np.quantile(e,.99)),p999=float(np.quantile(e,.999)),p9999=float(np.quantile(e,.9999)),row_l1_max=float(err.sum(axis=-1).max()),row_sum_max=float(outsum.max()),attn_sum=float(delta.sum()),attn_max=float(delta.max()),attn_count=delta.size,zeros=int((out[mask]==0).sum()),cutoff_count=int(zero.sum()),upper_failure=int(bad.sum()),mismatches=int(mism.sum()),x_abs_max=float(np.max(np.abs(raw[mask]))),c_abs_max=float(np.abs(cq).max()),z_abs_max=float(np.abs(z[mask]).max()),v_abs_max=float(np.abs(v).max()),worst_row=int(loc[0]),worst_col=int(loc[1]),worst_x=float(raw[loc]),worst_p=float(ref[loc]),worst_out=float(out[loc])))
   fh.flush();print(a.split,case["name"],n,flush=True)
 fh.close();(a.out/"failures.json").write_text(json.dumps(failures,indent=2)+"\n");(a.out/"source.json").write_text(json.dumps({"manifest_sha256":digest(a.root/"manifest.json"),"cases":len(cases),"configs":len(cfg),"numerics":"float64 logsumexp, grid exp and same-V matmul; unmodified FP32 same-forward hints","table":("materialized table indexed in-domain, with checked zero branch" if tables else "bounded in-range numerical emulation; no out-of-range fallback")+"; no proof"},indent=2)+"\n")
if __name__=="__main__":main()
