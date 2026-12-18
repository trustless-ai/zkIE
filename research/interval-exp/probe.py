#!/usr/bin/env python3
"""Offline exploration, not a proof or captured native Exp. See REPORT."""
import argparse, hashlib, json, time, resource
from pathlib import Path
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
import numpy as np

parser=argparse.ArgumentParser(); parser.add_argument("--capture-root",type=Path,required=True); parser.add_argument("--output-dir",type=Path,required=True); args=parser.parse_args(); ROOT=args.capture_root; OUT=args.output_dir

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def main():
    OUT.mkdir(exist_ok=False)
    idx=json.loads((ROOT/'index.json').read_text()); data=[]; coords=[]; sources=[]
    for case in idx['cases']:
        path=ROOT/case['name']/'attention.npz'
        assert sha(path)==case['capture_npz_sha256']
        n=case['token_count']; xs=[]; cs=[]
        with np.load(path,allow_pickle=False) as z:
            for layer in range(12):
                scores=z[f'layer_{layer:02d}_scores']; assert scores.dtype==np.float32 and scores.shape==(1,12,n,n)
                for head in range(12):
                    for row in range(n):
                        v=scores[0,head,row,:row+1]; assert np.isfinite(v).all()
                        xs.append((v-v.max()).astype(np.float32)); cs.extend((layer,head,row,c) for c in range(row+1))
        data.append(np.concatenate(xs)); coords.append(np.array(cs,dtype=np.int16)); sources.append(case['name'])
    results={'scope':'offline reconstruction; numpy exp, not original native exp; not a proof','index_sha256':sha(ROOT/'index.json'),'sources':sources,'tables':[],'seeds':[]}
    # conservative integer enclosure; Decimal.exp correctly rounded to 60 digits, then one decimal ULP outward.
    tables={}
    with localcontext() as ctx:
        ctx.prec=60
        for b in (4,8):
            sx=1<<b; first=-192*sx; keys=np.arange(first,1,dtype=np.int32)
            start=time.monotonic(); lo=[]; hi=[]
            err=Decimal(1)/(1<<24)
            for X in keys:
                a=max(Decimal(-192),(Decimal(int(X))-Decimal('0.5'))/sx)
                c=min(Decimal(0),(Decimal(int(X))+Decimal('0.5'))/sx)
                lo.append(max(Decimal(0),a.exp().next_minus()-err))
                hi.append(min(Decimal(1),c.exp().next_plus()+err))
            for ob in (8,16,24):
                sy=1<<ob
                # floor/ceil intentionally enclose all RNE values and are at most one integer wider than necessary.
                lower=np.array([int((v*sy-Decimal('0.5')).to_integral_value(rounding=ROUND_FLOOR)) for v in lo],dtype=np.int32)
                upper=np.array([int((v*sy+Decimal('0.5')).to_integral_value(rounding=ROUND_CEILING)) for v in hi],dtype=np.int32)
                tables[b,ob]=(lower,upper)
                table=np.column_stack((keys,lower,upper)).astype('<i4'); path=OUT/f'table-{b}-{ob}.bin'; table.tofile(path)
                widths=upper.astype(np.int64)-lower
                results['tables'].append({'input_bits':b,'output_bits':ob,'entries':len(keys),'bytes':path.stat().st_size,'sha256':sha(path),'build_elapsed_s':time.monotonic()-start,'width_min':int(widths.min()),'width_max':int(widths.max()),'width_mean':float(widths.mean()),'note':'int32 triples; wider enclosure; table arithmetic pending independent audit; no PCS/proof measured'})
    for seed in (173,2026,65537):
        rng=np.random.default_rng(seed); xs=[]; cs=[]
        for j,x in enumerate(data):
            s=rng.choice(len(x),min(50000,len(x)),replace=False); xs.append(x[s]); cs.append(np.column_stack((np.full(len(s),j),coords[j][s])))
        x=np.concatenate(xs); c=np.concatenate(cs).astype(np.int32); y=np.exp(x,dtype=np.float32)
        np.savez_compressed(OUT/f'seed-{seed}-raw.npz',input_f32=x,offline_numpy_exp_f32=y,coordinates=c)
        sr={'seed':seed,'count':len(x),'raw_sha256':sha(OUT/f'seed-{seed}-raw.npz'),'configurations':[]}
        for (b,ob),(lower,upper) in tables.items():
            sx=1<<b; sy=1<<ob; X=np.rint(x.astype(np.float64)*sx).astype(np.int64); Y=np.rint(y.astype(np.float64)*sy).astype(np.int64)
            inside=(x>=-192)&(x<=0); pos=np.clip(X+192*sx,0,len(lower)-1); ok=inside&(Y>=lower[pos])&(Y<=upper[pos]); width=upper[pos].astype(np.int64)-lower[pos]
            # literal single-value table uses nearest grid input and rounded NumPy Exp at grid point.
            single=np.rint(np.exp((X/sx).astype(np.float32),dtype=np.float32).astype(np.float64)*sy).astype(np.int64)
            failures=np.flatnonzero(~ok); pseudo=(Y!=lower[pos])&inside
            np.savez_compressed(OUT/f'seed-{seed}-{b}-{ob}.npz',X=X,Y=Y,lower=lower[pos],upper=upper[pos],interval_ok=ok,single_ok=inside&(Y==single),pseudo_value=lower[pos])
            sr['configurations'].append({'in_bits':b,'out_bits':ob,'in_range':int(inside.sum()),'interval_matches':int(ok.sum()),'single_matches':int((inside&(Y==single)).sum()),'max_sample_width':int(width[inside].max()),'mean_sample_width':float(width[inside].mean()),'pseudo_differs_from_hint':int(pseudo.sum()),'failure_indices':failures[:100].tolist()})
        results['seeds'].append(sr)
    results['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (OUT/'report.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
