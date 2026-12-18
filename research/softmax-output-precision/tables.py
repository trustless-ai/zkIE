#!/usr/bin/env python3
"""Checked RNE grid boundaries, table estimates and materialization microbenchmark."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import json,sys,time,platform,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"softmax-mixed"))
from study import bounds,q,digest
from sweep_config import BITS
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False);rows=[];actual=[]
assert q(np.array([.125,.375,.625,.875]),2).tolist()==[0.,.5,.5,1.]
assert q(q(np.array([.6875]),2),1)[0] != q(np.array([.6875]),1)[0]
for li in (18,20):
 for be in BITS:
  low,upper=bounds(li,be,27);ks=np.array([low-1,low,low+1,upper,upper+1],dtype=np.int64);v=q(np.exp(np.ldexp(ks.astype(float),-li)),be);assert v[0]==v[1]==0 and v[2]>0 and ks[-1]>upper
  entries=upper-low;rows.append(dict(lut_in=li,exp_bits=be,zero_cutoff=low,upper=upper,entries=entries,bytes_uint32=4*entries,bytes_uint64=8*entries,packed_bits_per_entry=be+1,packed_bytes=(entries*(be+1)+7)//8,field_column_bytes=8*entries,power_of_two_field_column_bytes=8*2**int(math.ceil(math.log2(entries)))))
  if be not in (20,22,24):continue
  path=out/(f"exp_in{li}_out{be}.npy");t=time.perf_counter();a=np.lib.format.open_memmap(path,mode="w+",dtype=np.uint32,shape=(entries,));chunk=1000000
  for start in range(0,entries,chunk):
   end=min(start+chunk,entries);k=np.arange(low+1+start,low+1+end,dtype=np.int64);a[start:end]=np.rint(np.exp(np.ldexp(k.astype(np.float64),-li))*2**be).astype(np.uint32)
  a.flush();build=time.perf_counter()-t;rng=np.random.default_rng(734);inds=rng.integers(0,entries,1000000);t=time.perf_counter();checksum=int(a[inds].astype(np.uint64).sum());lookup=time.perf_counter()-t
  assert int(a[0])>0 and int(a[-1])==2**be
  actual.append(dict(lut_in=li,exp_bits=be,entries=entries,array_bytes=entries*4,file_bytes=path.stat().st_size,build_seconds=build,lookup_count=len(inds),lookup_seconds=lookup,lookup_checksum=checksum,sha256=digest(path),file=path.name));del a
(out/"results.json").write_text(json.dumps(dict(estimates=rows,actual=actual,platform=platform.platform(),timing="single-thread numpy materialization to mmap including flush; 1M warm random mmap reads excluding proof, commitment and hash; numerical float64 exp"),indent=2)+"\n");print(json.dumps(actual,indent=2))
