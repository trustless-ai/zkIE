#!/usr/bin/env python3
"""Supplemental offline checks. Does not establish native-kernel error or prove binding."""
from pathlib import Path
import argparse, json, hashlib, resource
import numpy as np
parser=argparse.ArgumentParser(); parser.add_argument("--input-dir",type=Path,required=True); parser.add_argument("--output-dir",type=Path,required=True); args=parser.parse_args(); A=args.input_dir; B=args.output_dir
def sha(p):
 h=hashlib.sha256(); h.update(p.read_bytes()); return h.hexdigest()
def main():
 B.mkdir(exist_ok=False); result={'scope':'offline reconstructed values; no proof; negative controls exercise numeric predicate only','cases':[],'boundaries':[]}
 for b in (4,8):
  sx=1<<b
  for ob in (8,16,24):
   sy=1<<ob; table=np.fromfile(A/f'table-{b}-{ob}.bin',dtype='<i4').reshape(-1,3); low=np.maximum(table[:,1],0).astype(np.int64); high=np.minimum(table[:,2],sy).astype(np.int64)
   for seed in (173,2026,65537):
    d=np.load(A/f'seed-{seed}-{b}-{ob}.npz'); raw=np.load(A/f'seed-{seed}-raw.npz'); x=raw['input_f32']; X=d['X']; Y=d['Y']; pos=np.clip(X+192*sx,0,len(low)-1); inside=(x>=-192)&(x<=0); l=low[pos]; h=high[pos]; ok=inside&(l<=Y)&(Y<=h)
    alternative=np.where(Y!=l,l,np.where(Y<h,Y+1,Y)); has_alt=inside&(alternative!=Y)&(alternative>=l)&(alternative<=h)
    badlo=l-1; badhi=h+1
    assert np.all((badlo<l)|(badlo>h)) and np.all((badhi<l)|(badhi>h))
    p=B/f'seed-{seed}-{b}-{ob}.npz'; np.savez_compressed(p,interval_ok=ok,lower=l,upper=h,alternative=alternative,has_alternative=has_alt,failed_indices=np.flatnonzero(~ok))
    result['cases'].append({'seed':seed,'in_bits':b,'out_bits':ob,'count':len(x),'in_range':int(inside.sum()),'ok':int(ok.sum()),'integer_alternative_exists':int(has_alt.sum()),'max_width':int((h-l).max()),'sample_mean_width':float(np.mean((h-l)[inside])),'below_above_rejected':int(2*len(x)),'artifact_sha256':sha(p)})
   for center in (-192.,-1/(2*sx),0.):
    z=np.float32(center); x=np.array([np.nextafter(z,np.float32(-np.inf)),z,np.nextafter(z,np.float32(np.inf))],dtype=np.float32)
    X=np.rint(x.astype(np.float64)*sx).astype(np.int64); y=np.exp(x,dtype=np.float32); Y=np.rint(y.astype(np.float64)*sy).astype(np.int64); p=np.clip(X+192*sx,0,len(low)-1); inside=(x>=-192)&(x<=0); ok=inside&(Y>=low[p])&(Y<=high[p])
    for i in range(3): result['boundaries'].append({'in_bits':b,'out_bits':ob,'center':center,'input_bits':int(x.view(np.uint32)[i]),'input':float(x[i]),'X':int(X[i]),'Y':int(Y[i]),'in_range':bool(inside[i]),'accepted':bool(ok[i])})
 result['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 (B/'report.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
