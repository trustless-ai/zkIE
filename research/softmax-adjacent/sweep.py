#!/usr/bin/env python3
"""A(native), B(quantized X), C(original X); longdouble numerical references."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument("--capture",type=Path,required=True);p.add_argument("--case",required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--split",required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
def digest(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for x in iter(lambda:f.read(1048576),b""):h.update(x)
 return h.hexdigest()
m=json.loads((a.capture/"manifest.json").read_text());case=next(c for c in m["cases"] if c["name"]==a.case and c["split"]=="validation");path=a.capture/case["path"];assert digest(path)==case["sha256"];n=case["length"];mask=np.tril(np.ones((n,n),bool));rr,cc=np.nonzero(mask);L=np.longdouble;eps=np.finfo(L).eps
fields="split case length layer head bits count ab_eq ab_plus ab_minus ab_far ab_maxjump bc_eq bc_plus bc_minus bc_far bc_maxjump ac_eq ac_plus ac_minus ac_far ac_maxjump ab_row_pass bc_row_pass ac_row_pass unresolved_entries rows center_exact_sum center_exact_possible honest_exact_sum honest_sum_max center_sum_max center_mean_abs center_max_abs center_l1_max center_attn_max allowed_l1_max allowed_attn_upper_max worst_r worst_c worst_x worst_p worst_a worst_b worst_cint".split();f=(a.out/"records.csv").open("w",newline="");w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();ex=(a.out/"failures.jsonl").open("w");nearfile=(a.out/"unresolved.jsonl").open("w");nearcounts=0
with np.load(path) as d:
 for layer in range(2):
  X=d[f"layer{layer}.softmax.input"];P=d[f"layer{layer}.softmax.output"];V=d[f"layer{layer}.attn.c_attn.v"].reshape(1,n,12,64).transpose(0,2,1,3)
  for h in range(12):
   x=X[0,h].astype(np.float64);native=P[0,h].astype(np.float64);v=V[0,h].astype(np.float64);assert np.isfinite(x[mask]).all() and np.isfinite(native).all() and np.all(native[~mask]==0)
   xq=np.ldexp(np.rint(np.ldexp(x,27)),-27)
   def sm(z):
    z=np.where(mask,z,-np.inf).astype(L);z=z-z.max(axis=1,keepdims=True);e=np.exp(z);return e/e.sum(axis=1,keepdims=True)
   B=sm(xq);C=sm(x);bf=B[mask];cf=C[mask];pf=native[mask];vmax=np.max(np.abs(v),axis=0);vupper=np.max(vmax);lengths=np.arange(1,n+1)
   for b in range(12,33):
    scale=2**b; A=np.rint(pf*scale).astype(np.int64); bs=bf*L(scale);cs=cf*L(scale); BB=np.rint(bs).astype(np.int64);CC=np.rint(cs).astype(np.int64)
    # 80-bit heuristic uncertainty; flagged entries are not called certified.
    db=np.abs((bs-np.floor(bs))-L(.5));dc=np.abs((cs-np.floor(cs))-L(.5));tol=4096*eps*np.maximum(L(1),np.maximum(np.abs(bs),np.abs(cs)));near=(db<=tol)|(dc<=tol);nearidx=np.flatnonzero(near);nearcounts+=len(nearidx)
    for j in nearidx:
     nearfile.write(json.dumps(dict(split=a.split,case=a.case,layer=layer,head=h,bits=b,row=int(rr[j]),col=int(cc[j]),B_near=bool(db[j]<=tol[j]),C_near=bool(dc[j]<=tol[j]),B_scaled=str(bs[j]),C_scaled=str(cs[j]),tol=str(tol[j])))+"\n")
    def stat(d):return (int((d==0).sum()),int((d==1).sum()),int((d==-1).sum()),int((np.abs(d)>1).sum()),int(np.abs(d).max()))
    ab=A-BB;bc=BB-CC;ac=A-CC; st=[stat(x) for x in (ab,bc,ac)];passes=[]
    for delta in (ab,bc,ac):
     flags=np.zeros((n,n),dtype=bool);flags[mask]=np.abs(delta)>1;passes.append(int((~flags.any(axis=1)).sum()))
    fullB=np.zeros((n,n),np.float64);fullB[mask]=BB/scale;fullA=np.zeros((n,n),np.float64);fullA[mask]=A/scale;err=np.abs(fullB-native);row_l1=err.sum(axis=1);attn=np.abs((fullB-native)@v)
    sB=np.rint(fullB.sum(axis=1)*scale).astype(np.int64);sA=np.rint(fullA.sum(axis=1)*scale).astype(np.int64);k=scale-sB
    # Positive/negative capacities, overlap and parity give exact maximum row L1
    # versus center subject only to 0<=Y<=scale and exact row sum.
    plus=np.bincount(rr,weights=(BB<scale).astype(np.int64),minlength=n).astype(np.int64);minus=np.bincount(rr,weights=(BB>0).astype(np.int64),minlength=n).astype(np.int64);union=lengths;feasible=(k<=plus)&(-k<=minus);cap=np.minimum.reduce([union,2*plus-k,2*minus+k]);qmax=cap-((cap-k)&1);qmax=np.where(feasible,qmax,0)
    # This is a rigorous norm upper bound once the integer and same V are bound.
    allowed=qmax/scale; worst=int(np.argmax(np.abs(ab)));faridx=np.flatnonzero(np.abs(ab)>1)
    for kind,delta in (("AB",ab),("BC",bc),("AC",ac)):
     for j in np.flatnonzero(np.abs(delta)>1)[:16]:ex.write(json.dumps(dict(kind=kind,split=a.split,case=a.case,layer=layer,head=h,bits=b,row=int(rr[j]),col=int(cc[j]),input=float(x[rr[j],cc[j]]),input_quantized=float(xq[rr[j],cc[j]]),native=float(pf[j]),B=str(bf[j]),C=str(cf[j]),A=int(A[j]),Bint=int(BB[j]),Cint=int(CC[j]),jump=int(delta[j]),unresolved=bool(near[j])))+"\n")
    row=dict(split=a.split,case=a.case,length=n,layer=layer,head=h,bits=b,count=len(ab),ab_eq=st[0][0],ab_plus=st[0][1],ab_minus=st[0][2],ab_far=st[0][3],ab_maxjump=st[0][4],bc_eq=st[1][0],bc_plus=st[1][1],bc_minus=st[1][2],bc_far=st[1][3],bc_maxjump=st[1][4],ac_eq=st[2][0],ac_plus=st[2][1],ac_minus=st[2][2],ac_far=st[2][3],ac_maxjump=st[2][4],ab_row_pass=passes[0],bc_row_pass=passes[1],ac_row_pass=passes[2],unresolved_entries=len(nearidx),rows=n,center_exact_sum=int((sB==scale).sum()),center_exact_possible=int(feasible.sum()),honest_exact_sum=int((sA==scale).sum()),honest_sum_max=float(np.abs(sA/scale-1).max()),center_sum_max=float(np.abs(sB/scale-1).max()),center_mean_abs=float(err[mask].mean()),center_max_abs=float(err[mask].max()),center_l1_max=float(row_l1.max()),center_attn_max=float(attn.max()),allowed_l1_max=float(allowed.max()),allowed_attn_upper_max=float(allowed.max()*vupper),worst_r=int(rr[worst]),worst_c=int(cc[worst]),worst_x=float(x[rr[worst],cc[worst]]),worst_p=float(pf[worst]),worst_a=int(A[worst]),worst_b=int(BB[worst]),worst_cint=int(CC[worst]));w.writerow(row)
   f.flush();ex.flush();nearfile.flush();print(a.split,a.case,layer,h,"unresolved",nearcounts,flush=True)
f.close();ex.close();nearfile.close();(a.out/"provenance.json").write_text(json.dumps(dict(source_sha256=case["sha256"],manifest_sha256=digest(a.capture/"manifest.json"),native="unmodified same-forward FP32 X P V",reference="numpy longdouble exp/sum, not certified; near half-grid flagged",longdouble_eps=str(eps),unresolved_count=nearcounts),indent=2)+"\n")
