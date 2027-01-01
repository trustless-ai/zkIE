#!/usr/bin/env python3
"""Export aggregate evidence only; raw tensors and tokens remain internal."""
import argparse,csv,hashlib,json,shutil
from pathlib import Path

def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)

def flat(r):
    return {k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in r.items()}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--census',type=Path,required=True);p.add_argument('--inverse',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cases=[];layers=[];ranges=[];floats=[];comparisons=[]
    for file in sorted((a.evidence/'full').glob('*/summary.json')):
        s=json.loads(file.read_text());name=s['case']
        for mode,m in s['logits'].items():cases.append(flat(dict(case=name,length=s['length'],mode=mode,**m)))
        comparisons.append(flat(dict(case=name,**s['fused_vs_tied'])))
        for l in s['layers']:
            for key,value in l.items():
                if key!='layer':layers.append(flat(dict(case=name,layer=l['layer'],metric=key,**(value if isinstance(value,dict) else {'value':value}))))
        for l in s['floating']['layer_equivalence']:floats.append(dict(case=name,comparison='rotated_vs_native64_hidden',**l))
        for key in ['fused_vs_native64','tied_vs_native64','native64_vs_fp32']:floats.append(flat(dict(case=name,layer=12,comparison=key,**s['floating'][key])))
        census=json.loads((file.parent/'census.json').read_text());ranges.extend(flat(r) for r in census['ranges'])
    for name,rows in [('logits',cases),('layers',layers),('ranges',ranges),('float-equivalence',floats),('head-comparison',comparisons)]:write_csv(a.out/(name+'.csv'),rows)
    historical=[]
    for mode,root,basis in [('original18',a.census,'original'),('inverse19',a.inverse,'stage dependent: original LN, rotated residual')]:
        for file in sorted(root.glob('*/census.json')):
            for row in json.loads(file.read_text())['ranges']:
                if row['stage'].startswith(('ln1.','ln2.','final_ln.')) or row['stage'] in ['input','shared','output','block.output']:
                    historical.append(flat(dict(mode=mode,basis=basis,**row)))
    write_csv(a.out/'historical-ranges.csv',historical)
    for name in ['manifest.json','static-capacity.json','head-storage.json']:shutil.copy2(a.evidence/'full'/name,a.out/name)
    for name in ['full.json','head-study.json','contract-capacity.json','source.json']:
        if (a.evidence/name).exists():shutil.copy2(a.evidence/name,a.out/name)
    manifest=[]
    for f in sorted(a.evidence.rglob('*')):
        if f.is_file() and f.name not in ['aggregate.log','evidence-manifest.json']:
            manifest.append(dict(file=str(f.relative_to(a.evidence)),bytes=f.stat().st_size,sha256=sha(f)))
    (a.out/'evidence-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    modes={}
    for row in cases:
        m=modes.setdefault(row['mode'],dict(cases=0,top1=0));m['cases']+=1;m['top1']+=int(row['top1_agrees'])
    print(json.dumps(dict(modes=modes,range_rows=len(ranges),float_rows=len(floats),evidence_files=len(manifest)),indent=2))
if __name__=='__main__':main()
