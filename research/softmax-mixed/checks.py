#!/usr/bin/env python3
"""Mathematical boundary checks and physical table timing, offline only."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import json,hashlib,time,platform,sys
from fractions import Fraction
from pathlib import Path
import numpy as np
from study import bounds,q
out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
records=[]
for b in [16,20,24,27,30]:
 for i in [12,14,16,18,20,22,24]:
  k,u=bounds(i,b,27)
  # Mathematical input interval leading to zero has endpoint (k+1/2)/2^i;
  # endpoint maps to k iff k is even. Check exact integer midpoint arithmetic.
  midpoint=Fraction(2*k+1,2**(i+1)); assert midpoint.denominator>0
  around=np.array([k-1,k,k+1,u,u+1],dtype=np.int64)
  rounded=q(np.exp(np.ldexp(around.astype(float),-i)),b)
  assert np.all(rounded[:2]==0) and rounded[2]>0
  assert around[-1]>u
  records.append(dict(input_bits=i,exp_bits=b,zero_at_or_below=k,upper=u,zero_raw_grid_boundary_num=midpoint.numerator,zero_raw_grid_boundary_den=midpoint.denominator,midpoint_inclusive=(k%2==0),adjacent_outputs=rounded.tolist(),reduced_entries=u-k,old_entries=59*(2**i)+1,reduced_bytes=8*(u-k),old_bytes=8*(59*(2**i)+1)))
# Build truly materialized 27-bit table; hash and time separately from query.
measured=[]
for i in [12,14,16,18,20]:
 k,u=bounds(i,27,27);t=time.perf_counter(); idx=np.arange(k+1,u+1,dtype=np.int64); table=np.rint(np.exp(np.ldexp(idx.astype(float),-i))*2**27).astype(np.int64); build=time.perf_counter()-t
 rng=np.random.default_rng(3819); queries=rng.integers(0,len(table),size=1000000); t=time.perf_counter(); values=table[queries]; checksum=int(values.sum()); lookup=time.perf_counter()-t
 path=out/("table_"+str(i)+"_27.npy");np.save(path,table); h=hashlib.sha256(path.read_bytes()).hexdigest()
 measured.append(dict(input_bits=i,output_bits=27,entries=len(table),array_bytes=table.nbytes,build_seconds=build,queries=len(queries),lookup_seconds=lookup,lookup_checksum=checksum,sha256=h,file=path.name))
(out/"results.json").write_text(json.dumps(dict(bounds=records,measured=measured,platform=platform.platform(),scope="single-thread NumPy build and index only; file write, commitment and proof excluded; float64 exp/RNE numerical values"),indent=2)+"\n")
print(json.dumps(measured,indent=2))
