#!/usr/bin/env python3
"""Pin archived inputs and generate directly rounded EXP tables offline."""
from shared import *
import argparse,decimal

def tables(precision):
    with decimal.localcontext() as ctx:
        ctx.prec=precision;D=decimal.Decimal
        step=(D(1)/16384).exp();v=D(-12).exp();rows={f:[] for f in [12,13,14,15]};gap=D(1)
        for i in range(196609):
            if i==196608:v=D(1)
            for f in rows:
                q=v*(1<<f);n=q.to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
                rows[f].append(int(n));gap=min(gap,abs(q-(q.to_integral_value(rounding=decimal.ROUND_FLOOR)+D('.5'))))
            v*=step
        return {f:np.array(v,dtype='<i8') for f,v in rows.items()},str(gap)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    old=Path('/data/zkie/zkie-step4218-evidence/census');recent=Path('/data/zkie/zkie-step42201-evidence')
    cases=[]
    for d in sorted(old.iterdir()):
        if d.is_dir() and (d/'tokens.npy').exists():
            cases.append(dict(name='historical-'+d.name,group='historical9',tokens=np.load(d/'tokens.npy').reshape(-1).tolist(),archive=str(d),historical=True))
    assert len(cases)==9
    for case in json.loads((recent/'fixtures/cases.json').read_text()):
        cases.append(dict(name=case['name'],group=case['group'],tokens=case['tokens'],archive=str(recent/'cases'/case['name']),historical=False))
    assert len(cases)==381
    dump(a.out/'cases.json',cases)
    t,g=tables(50);t2,g2=tables(80)
    assert all(np.array_equal(t[f],t2[f]) for f in t)
    oldtable=Path('/data/zkie/zkie-step4215-evidence/round2/exp-q14-q15-clip12.i64le')
    assert np.array_equal(t[15],np.fromfile(oldtable,dtype='<i8'))
    for f,v in t.items():v.tofile(a.out/f'exp-q14-q{f}.i64le')
    dump(a.out/'table-manifest.json',dict(method='Decimal exp recurrence at50 and80 digits; RNE direct target scale; all786436 entries agree; Q15 exact archived equality',minimum_half_distance50=g,minimum_half_distance80=g2,source_q15=sha(oldtable),tables={str(f):sha(a.out/f'exp-q14-q{f}.i64le') for f in t}))
if __name__=='__main__':main()
