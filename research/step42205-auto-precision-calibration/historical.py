"""Actual frozen old entrypoint checks after shared-kernel extraction."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import sys,argparse,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common import numeric as c
from common.rotated import zero_rms,integer_heads
from common.block import block
from common.dataset import load_cases,dump

def main():
    ap=argparse.ArgumentParser()
    for k in ['fixtures','previous','tables','out']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();head=dict(np.load(a.previous/'configs/head.npz'));cases=load_cases(a.fixtures/'cases.json')
    chosen=[v for v in cases if v['name'] in ['historical-code-16','historical-prose-500','new-repeated-07']];assert len(chosen)==3
    exp={f:np.fromfile(a.tables/f'exp-q14-q{f}.i64le',dtype='<i8') for f in (12,15)};gt=np.fromfile('/data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le',dtype='<i8');results=[]
    for case in chosen:
        for mode in ('r1','r1r2r3'):
            start=time.monotonic();ids=case['tokens'];x=c.add(head['embedding'][ids],head['position'][:len(ids)])
            for i in range(12):
                p=dict(np.load(a.previous/f'configs/{mode}-{i}.npz'));p.update(g1=None,b1=None,g2=None,b2=None)
                x,_=block(x,p,exp[12 if i==11 else 15],gt,lambda *args:None,12 if i==11 else 15,zero_rms)
            _,tied,_=integer_heads(zero_rms(x[-1:]),head);np.testing.assert_array_equal(tied,np.load(a.previous/f'cases/{case["name"]}/{mode}-logits.npy'))
            results.append(dict(case=case['name'],mode=mode,logits_equal=True,elements=len(tied),seconds=time.monotonic()-start));print(results[-1],flush=True)
    dump(a.out,results)
if __name__=='__main__':main()
