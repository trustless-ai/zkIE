"""Publish aggregate results only; raw traces/weights remain internal."""
from shared import *
from analyze import csvwrite
import argparse,csv,gzip,shutil

def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    src=a.evidence/'analysis';groups={}
    with (src/'position-ranges.csv').open() as f:
        for r in csv.DictReader(f):
            if r['kind']!='base':continue
            key=(r['group'],r['mode'],int(r['layer']),int(r['position']))
            z=groups.setdefault(key,dict(group=key[0],mode=key[1],layer=key[2],position=key[3],cases=0,min=float('inf'),max=-float('inf'),**{f'channel_{ch}_sum':0. for ch in CHANNELS},**{f'count_gt_{t}':0 for t in THRESHOLDS}))
            z['cases']+=1;z['min']=min(z['min'],float(r['min']));z['max']=max(z['max'],float(r['max']))
            for ch in CHANNELS:z[f'channel_{ch}_sum']+=float(r[f'channel_{ch}'])
            for t in THRESHOLDS:z[f'count_gt_{t}']+=int(r[f'count_gt_{t}'])
    csvwrite(src/'position-group-aggregates.csv',list(groups.values()))
    for f in src.iterdir():
        if f.name=='position-ranges.csv':continue
        if f.suffix=='.csv':
            with f.open('rb') as inp,gzip.GzipFile(filename=str(a.out/(f.name+'.gz')),mode='wb',mtime=0) as out:shutil.copyfileobj(inp,out)
        elif f.suffix in ['.json','.png']:shutil.copyfile(f,a.out/f.name)
    for name in ['fixture-summary.json','cases.json']:shutil.copyfile(a.evidence/'fixtures'/name,a.out/name)
    raw=[]
    for f in sorted(a.evidence.rglob('*')):
        if f.is_file() and 'plot-deps' not in f.relative_to(a.evidence).parts and not f.is_relative_to(a.out):raw.append(dict(path=str(f.relative_to(a.evidence)),bytes=f.stat().st_size,sha256=sha(f)))
    dump(a.out/'internal-evidence-manifest.json',dict(root=str(a.evidence),files=raw,scope='Raw weights and tensor files are not published; hashes refer to retained internal evidence.'))
if __name__=='__main__':main()
