#!/usr/bin/env python3
"""Build real low-precision Exp tables, verify indexed values and record costs."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import argparse,hashlib,json,math,time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--frozen',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=False);cfg=json.loads(a.frozen.read_text());lo,hi=cfg['table_domain']; rows=[]
for b in [4,8,12,16]:
 b_out=40; left=lo*(1<<b);right=hi*(1<<b);count=right-left+1;start=time.perf_counter();idx=np.arange(left,right+1,dtype=np.int64); X=idx.astype(np.float64)/(1<<b); Y=np.rint(np.exp(X)*(1<<b_out)).astype(np.int64); elapsed=time.perf_counter()-start;path=a.out/f'exp-in{b}-out{b_out}.npy';np.save(path,Y,allow_pickle=False)
 rng=np.random.default_rng(731+b); test=rng.integers(0,count,size=min(count,10000),dtype=np.int64); got=Y[test]; expected=np.rint(np.exp((test+left).astype(np.float64)/(1<<b))*(1<<b_out)).astype(np.int64);assert np.array_equal(got,expected)
 h=hashlib.sha256(path.read_bytes()).hexdigest();rows.append({'input_fraction_bits':b,'output_fraction_bits':b_out,'integer_index_lower':left,'integer_index_upper':right,'entries':count,'array_bytes':int(Y.nbytes),'npy_file_bytes':path.stat().st_size,'temporary_index_and_value_bytes':int(idx.nbytes+X.nbytes+Y.nbytes),'construct_seconds':elapsed,'file_sha256':h,'validation':'10000 deterministic indices or all if smaller; same float64 NumPy expression, not a directed-rounding certificate','static_commitment_or_proof':'not measured'})
(a.out/'tables.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
