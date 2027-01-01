"""Last-token numeric head microbenchmark on saved states, not proof cost."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from rotation import *
from common import numeric as c
from common.dataset import load_cases,dump
from common.gpt2 import sha
from analyze import csv_write
import argparse,time,statistics

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--configs',type=Path,required=True);ap.add_argument('--cases',type=Path,required=True);ap.add_argument('--fixtures',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    h=dict(np.load(a.configs/'head.npz'));cases=load_cases(a.fixtures/'cases.json');rows=[]
    def fused(l):return c.add(c.matmul(l,h['fused_weight']),h['fused_bias'])[0]
    def tied(l):
        start=time.perf_counter_ns();aff=c.add(c.rescale(c.matmul(l,h['tied_transform']),12,False),h['tied_bias']);mid=time.perf_counter_ns();out=c.matmul(aff,h['embedding'].T)[0];end=time.perf_counter_ns()
        return out,mid-start,end-mid
    for idx in [0,1,8,381,428]:
        folder=a.cases/cases[idx]['name']
        for mode in MODES[1:]:
            l=zero_rms(np.load(folder/f'{mode}-final-hidden.npy')[-1:])
            expected_f=np.load(folder/f'{mode}-fused-logits.npy');expected_t=np.load(folder/f'{mode}-logits.npy')
            np.testing.assert_array_equal(fused(l),expected_f);np.testing.assert_array_equal(tied(l)[0],expected_t)
            for rep in range(7):
                # Alternate call order; exact output assertions are outside timed regions.
                if rep%2:
                    t0=time.perf_counter_ns();to,aff,dot=tied(l);t1=time.perf_counter_ns();f0=time.perf_counter_ns();fo=fused(l);f1=time.perf_counter_ns()
                else:
                    f0=time.perf_counter_ns();fo=fused(l);f1=time.perf_counter_ns();t0=time.perf_counter_ns();to,aff,dot=tied(l);t1=time.perf_counter_ns()
                np.testing.assert_array_equal(fo,expected_f);np.testing.assert_array_equal(to,expected_t)
                rows.append(dict(case=cases[idx]['name'],mode=mode,repeat=rep,fused_ns=f1-f0,tied_ns=t1-t0,tied_affine_ns=aff,tied_vocab_ns=dot))
    csv_write(a.out/'head-timing.csv',rows)
    dump(a.out/'head-timing-summary.json',dict(config_manifest_sha=sha(a.configs/'manifest.json'),samples=len(rows),warmups=15,threads=1,median_ns={k:statistics.median(r[k] for r in rows) for k in ['fused_ns','tied_ns','tied_affine_ns','tied_vocab_ns']},scope='actual saved last-token numeric microbenchmark, no proof or whole-model timing; nested times not additive to totals twice'))
if __name__=='__main__':main()
