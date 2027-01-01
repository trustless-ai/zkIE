"""Finalize completed numeric evidence; exports only aggregates, never raw arrays."""
import argparse,collections,gzip,hashlib,json,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.dataset import dump
from common.gpt2 import sha


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--evidence',type=Path,required=True);a=ap.parse_args();e=a.evidence
    assert (e/'analysis.complete').exists(),'all four workers and postprocessing must finish first'
    cfg=json.loads((e/'configs/manifest.json').read_text());mh=sha(e/'configs/manifest.json')
    for n,h in cfg['files'].items():assert sha(e/'configs'/n)==h,n
    workers=[json.loads((e/f'cases/worker-{i}.json').read_text()) for i in range(4)]
    assert sum(w['cases'] for w in workers)==477
    assert len({w['source_sha'] for w in workers})==1
    assert all(w['config_manifest_sha']==mh for w in workers)
    cases=sorted((e/'cases').glob('*/summary.json'));assert len(cases)==477
    counts=collections.Counter()
    different=collections.Counter()
    for p in cases:
        z=json.loads(p.read_text());assert z['config_manifest_sha']==mh
        counts[z['split']]+=1
        for mode,r in z['modes'].items():different[mode]+=r['fixed_integer_different'] or 0
    assert counts=={'calibration':48,'old_holdout':357,'new_holdout':72}
    # Full internal manifest: hashes and relative filenames, no file contents.
    excluded={'evidence-manifest.json','evidence-summary.json','evidence.txt','analysis-controller.txt','analysis.complete'}
    files={str(p.relative_to(e)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(e.rglob('*')) if p.is_file() and p.name not in excluded and 'public' not in p.parts}
    dump(e/'evidence-manifest.json',files)
    out=e/'aggregate/public';out.mkdir(exist_ok=True);public={}
    for p in sorted((e/'aggregate').glob('*.csv'))+sorted((e/'capacity').glob('*.csv')):
        raw=p.read_bytes();dest=out/(p.name+'.gz');dest.write_bytes(gzip.compress(raw,mtime=0))
        public[p.name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),compressed_bytes=dest.stat().st_size,compressed_sha256=sha(dest))
    dump(out/'csv-manifest.json',public)
    summary=dict(evaluation_source=workers[0]['source_sha'],analysis_source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),config_manifest_sha=mh,split_counts=dict(counts),frozen_files_verified=len(cfg['files']),cases=477,full_integer_inferences=1431,blocks=17172,fixed_integer_different_coordinates=dict(different),evaluated_logit_coordinates_per_mode=477*50257,fixed_control_logit_coordinates_per_mode=429*50257,internal_evidence=str(e),internal_manifest_sha256=sha(e/'evidence-manifest.json'),internal_files=len(files),internal_bytes=sum(v['bytes'] for v in files.values()),workers=workers,note='No proof, production Model, compiled padding or cryptographic review performed. Numeric contract failures are reported separately, not suppressed.')
    dump(e/'evidence-summary.json',summary);dump(e/'aggregate/evidence-summary.json',summary)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
