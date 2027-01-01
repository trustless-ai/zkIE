"""Publish only aggregate tables/metadata; never NPZ weights or NPY traces."""
import argparse,gzip,hashlib,json,shutil
from pathlib import Path

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--aggregate',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    raw={}
    for p in sorted(a.aggregate.iterdir()):
        if p.suffix=='.csv':
            dest=a.out/(p.name+'.gz');dest.write_bytes(gzip.compress(p.read_bytes(),compresslevel=9,mtime=0));raw[p.name]=dict(sha256=digest(p),bytes=p.stat().st_size,compressed_sha256=digest(dest))
        elif p.name in ['completion.json','capacity-manifest.json','shared-head-static.json','review-summary.json','head-timing-summary.json']:
            shutil.copyfile(p,a.out/p.name)
    (a.out/'csv-manifest.json').write_text(json.dumps(raw,indent=2)+'\n')
if __name__=='__main__':main()
