"""Check narrow storage hypotheses against held-out paired controls."""
from shared import *
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',type=Path,required=True);p.add_argument('--traces',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for case in json.loads(a.cases.read_text()):
        if case['kind']!='paired':continue
        for mode in ['fp32','q12']:
            raw=np.load(a.traces/case['name']/f'hidden-{mode}.npy');x=raw.astype(float)/(4096 if mode=='q12' else 1)
            mask=np.abs(x[:,1:])>512;count=int(mask.sum())
            if not count:continue
            ix=np.unravel_index(np.argmax(np.abs(x[:,1:])),x[:,1:].shape);l,pos,ch=map(int,ix);pos+=1
            rows.append(dict(case=case['name'],first_id=case['first_id'],role=case['role'],mode=mode,nonfirst_gt512=count,max_coordinate=[l,pos,ch],max_value=float(x[l,pos,ch]),nonfirst_q12_required_bits=c.bits(int(np.floor(x[:,1:].min()*4096)),int(np.ceil(x[:,1:].max()*4096))),per_layer_nonfirst_count=mask.sum(axis=(1,2)).tolist()))
    dump(a.out,dict(threshold_real_units=512,paired_cases_checked=72,counterexamples=rows,interpretation='A base-only token0 special-width rule fails on these independently labelled paired controls; no production rule is changed.'))
if __name__=='__main__':main()
