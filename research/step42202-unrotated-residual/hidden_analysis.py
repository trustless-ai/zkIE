#!/usr/bin/env python3
"""Frozen hidden-state errors/outliers; no inference or new FP reference."""
from shared import *
import argparse,csv

def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for case in json.loads((a.evidence/'fixtures/cases.json').read_text()):
        src=Path(case['archive']);name=case['name'];recent=not case['historical']
        old=np.load(src/'hidden-q12.npy',mmap_mode='r') if recent else [np.load(src/f'hidden-{i}.npy',mmap_mode='r') for i in range(12)]
        fp=np.load(src/'hidden-fp32.npy',mmap_mode='r') if recent else None
        historical=json.loads((src/'census.json').read_text()) if not recent else None
        for f in [15,14,13,12]:
            for layer in (range(12) if f==15 else [11]):
                x=old[layer] if f==15 else np.load(a.evidence/'final-cases'/name/f'block11-q{f}.npy',mmap_mode='r')
                lo,hi=int(x.min()),int(x.max());at=np.unravel_index(np.argmax(np.abs(x)),x.shape)
                errors=None
                if recent:errors=metrics.errors(x.astype(float)/4096-fp[layer].astype(float))
                elif f==15:
                    matches=[r for r in historical['errors'] if r['layer']==layer and r['stage']=='output']
                    if matches:
                        errors={k:matches[0][k] for k in ['mae','rmse','signed_mean','max','p99','p999']};errors['centered_rmse']=float(max(0,errors['rmse']**2-errors['signed_mean']**2)**.5)
                rows.append(dict(case=name,layer=layer,prob_bits=f,min=lo,max=hi,signed_bits=c.bits(lo,hi),abs_max_token=int(at[0]),abs_max_channel=int(at[1]),
                    outliers_abs_gt512=int(np.count_nonzero(np.abs(x)>512*4096)),outside_signed25=int(np.count_nonzero((x<-(1<<24))|(x>=(1<<24)))),
                    fp32_reference='saved native hidden' if recent else ('archived stage error' if f==15 else 'not retained; logits comparison complete'),
                    **{'error_'+k:errors[k] if errors else None for k in ['mae','rmse','signed_mean','centered_rmse','max','p99','p999']}))
    with (a.out/'hidden-errors-outliers.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
