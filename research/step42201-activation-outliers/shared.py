"""Research imports and statistics; no copied production operator."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import importlib.util,sys,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
c=load('census18','research/step4218-numeric-census/census.py')
metrics=load('metrics20','research/step4220-rotated-layernorm/metrics.py')
rotation=load('rotation19','research/step4219-numeric/rotation.py')
CHANNELS=[138,378,447];CONTROLS=[0,100,500];THRESHOLDS=[8,32,128,512]
def sha(p):return c.sha(p)
def dump(path,x):Path(path).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def contribution(a,w,b,target,integer=False):
    if integer:
        products=[int(x)*int(y) for x,y in zip(a,w)];total=sum(products)+int(b)
        if total!=int(target):raise AssertionError('integer projection reconstruction')
        error=0;limit=0
    else:
        products=np.asarray(a,dtype=np.float64)*np.asarray(w,dtype=np.float64)
        total=float(np.sum(products,dtype=np.float64)+float(b));error=abs(total-float(target))
        n=len(products)+1;u=2**-24;limit=n*u/(1-n*u)*(float(np.abs(products).sum())+abs(float(b)))+1e-6
        if error>limit:raise AssertionError('FP32 reconstruction exceeds accumulation bound')
    absolute=sum(abs(v) for v in products);net=sum(products)
    order=sorted(range(len(products)),key=lambda i:(-abs(products[i]),i));top={}
    for k in [1,5,10,50]:
        vals=[products[i] for i in order[:k]]
        top[str(k)]=dict(indices=order[:k],signed_sum=float(sum(vals)),absolute_sum=float(sum(abs(v) for v in vals)),
            signed_over_sum_abs=float(sum(vals)/absolute) if absolute else None,
            abs_over_sum_abs=float(sum(abs(v) for v in vals)/absolute) if absolute else None,
            signed_over_net=float(sum(vals)/net) if net else None)
    return dict(total=float(total),bias=float(b),net=float(net),sum_abs=float(absolute),positive=float(sum(v for v in products if v>0)),negative=float(sum(v for v in products if v<0)),
        cancellation=float(1-abs(net)/absolute) if absolute else 0,reconstruction_error=float(error),fp32_bound=float(limit),top=top)
