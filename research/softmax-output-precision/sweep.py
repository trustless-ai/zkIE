#!/usr/bin/env python3
"""Joint softmax precision sweep on retained native captures. Coord grant required."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"softmax-mixed"))
from study import bounds,q,digest
from sweep_config import BITS, partition
p=argparse.ArgumentParser();p.add_argument("--capture",type=Path,required=True);p.add_argument("--case",required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
m=json.loads((a.capture/"manifest.json").read_text());case=next(c for c in m["cases"] if c["name"]==a.case and c["split"]=="validation");path=a.capture/case["path"];assert digest(path)==case["sha256"];n=case["length"];mask=np.tril(np.ones((n,n),bool));rr,cc=np.nonzero(mask)
fields="case length layer head lut_in exp_bits hint_bits count native_zeros exp_zeros exp_new_zeros exp_lost_mass final_zeros final_new_zeros final_lost_mass match abs_sum abs_max err_hist row_l1_max row_l1_sum row_sum_max row_sum_sum attn_max attn_sum attn_count exp_approx_sum exp_approx_max hint_round_sum hint_round_max double_count double_abs_sum double_abs_max upper_oob cutoff_ref_mismatch exp_ref_mismatch worst_row worst_col worst_native worst_out".split()
f=(a.out/"records.csv").open("w",newline="");w=csv.DictWriter(f,fieldnames=fields);w.writeheader();bad=[]
with np.load(path) as d:
 for layer in range(2):
  X=d[f"layer{layer}.softmax.input"];P=d[f"layer{layer}.softmax.output"];V=d[f"layer{layer}.attn.c_attn.v"].reshape(1,n,12,64).transpose(0,2,1,3)
  for h in range(12):
   raw=X[0,h].astype(np.float64);native=P[0,h].astype(np.float64);v=V[0,h].astype(np.float64);assert (native[~mask]==0).all();pflat=native[mask];nz=pflat!=0; nzero=int((~nz).sum());x=q(raw,27);x=np.where(mask,x,-np.inf);mx=x.max(axis=1,keepdims=True);C=mx+np.log(np.exp(x-mx).sum(axis=1,keepdims=True));cq=q(C,27)
   for li in (18,20):
    z=(x-cq)[mask];k=np.rint(np.ldexp(z,li)).astype(np.int64);grid=np.ldexp(k.astype(np.float64),-li);exact=np.exp(grid)
    for be in BITS:
     low,upper=bounds(li,be,27);under,inside,over=partition(k,low,upper)
     if over.any():bad.append(dict(case=a.case,layer=layer,head=h,li=li,be=be,reason="upper",count=int(over.sum()),sample=k[over][:32].tolist()))
     expq=np.zeros_like(exact);expq[inside]=q(exact[inside],be);full=q(exact,be);refdiff=(expq!=full)&(~over);exp_zero=expq==0;exp_new=exp_zero&nz
     if refdiff.any():bad.append(dict(case=a.case,layer=layer,head=h,li=li,be=be,reason="zero_branch_mismatch",count=int(refdiff.sum()),sample=k[refdiff][:32].tolist()))
     exp_err=np.abs(expq-exact)
     for bh in BITS:
      y=q(expq,bh);direct=q(exact,bh);diff=np.abs(y-direct);e=np.abs(y-pflat);fullout=np.zeros((n,n),dtype=np.float64);fullout[mask]=y;fullerr=np.abs(fullout-native);row_l1=fullerr.sum(axis=1);row_sum=np.abs(fullout.sum(axis=1)-1);av=np.abs((fullout-native)@v);finalzero=y==0;newzero=finalzero&nz
      # Counts zero separately then exponent buckets: e <= 2^-52, ..., e > 1.
      nonzero=e[e>0];expbucket=np.floor(np.log2(nonzero)).astype(np.int32)+52;hist=np.bincount(np.clip(expbucket,0,53),minlength=54).tolist();idx=int(np.argmax(e))
      w.writerow(dict(case=a.case,length=n,layer=layer,head=h,lut_in=li,exp_bits=be,hint_bits=bh,count=len(e),native_zeros=nzero,exp_zeros=int(exp_zero.sum()),exp_new_zeros=int(exp_new.sum()),exp_lost_mass=float(pflat[exp_new].sum()),final_zeros=int(finalzero.sum()),final_new_zeros=int(newzero.sum()),final_lost_mass=float(pflat[newzero].sum()),match=int((y==q(pflat,bh)).sum()),abs_sum=float(e.sum()),abs_max=float(e[idx]),err_hist=json.dumps([int((e==0).sum())]+hist,separators=(",",":")),row_l1_max=float(row_l1.max()),row_l1_sum=float(row_l1.sum()),row_sum_max=float(row_sum.max()),row_sum_sum=float(row_sum.sum()),attn_max=float(av.max()),attn_sum=float(av.sum()),attn_count=av.size,exp_approx_sum=float(exp_err.sum()),exp_approx_max=float(exp_err.max()),hint_round_sum=float(np.abs(y-expq).sum()),hint_round_max=float(np.abs(y-expq).max()),double_count=int((diff!=0).sum()),double_abs_sum=float(diff.sum()),double_abs_max=float(diff.max()),upper_oob=int(over.sum()),cutoff_ref_mismatch=int(refdiff.sum()),exp_ref_mismatch=int((expq[inside]!=full[inside]).sum()),worst_row=int(rr[idx]),worst_col=int(cc[idx]),worst_native=float(pflat[idx]),worst_out=float(y[idx])))
  f.flush();print(a.case,"layer",layer,"head",h,flush=True)
f.close();(a.out/"failures.json").write_text(json.dumps(bad,indent=2)+"\n");(a.out/"provenance.json").write_text(json.dumps(dict(case=case["name"],length=n,source_sha256=case["sha256"],manifest_sha256=digest(a.capture/"manifest.json"),configurations=2*len(BITS)**2,rounding="RNE at EXP and final stages",exp="bounded numerical grid emulation, separate direct untruncated numerical reference",attention="same-forward unmodified native V promoted to float64",native="original eager FP32 score and probability; C is reconstructed float64 logsumexp"),indent=2)+"\n")
if bad: raise SystemExit("FAILED: see failures.json")
