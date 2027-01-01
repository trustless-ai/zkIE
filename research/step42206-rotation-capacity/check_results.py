"""Cross-check finished numeric tables against their sufficient arithmetic bounds."""
import sys,csv,json,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.dataset import dump

def read(p):return list(csv.DictReader(Path(p).open()))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--evidence',type=Path,required=True);e=ap.parse_args().evidence
    ports=read(e/'capacity/ports.csv');p={(r['mode'],r['layer'],r['kind'],r['head'],r['channel']):r for r in ports}
    checks=0
    for r in read(e/'aggregate/channel-ranges.csv'):
        s=p[(r['mode'],r['layer'],r['kind'],r['head'],r['channel'])]
        assert int(s['lo'])<=int(r['min'])<=int(r['max'])<=int(s['hi']),r
        checks+=1
    st={(r['mode'],r['layer']):r for r in read(e/'capacity/static.csv') if r['bucket']=='1024'}
    fields={'input':('input_lo','input_hi'),'shared':('shared_lo','shared_hi'),'output':('output_lo','output_hi'),'attention_projection':('projection_lo','projection_hi'),'projection':('mlp_lo','mlp_hi')}
    aggregate=0
    for r in read(e/'aggregate/tensor-ranges.csv'):
        if r['stage'] not in fields or r['layer']=='12':continue
        s=st[(r['mode'],r['layer'])];lo,hi=fields[r['stage']]
        assert int(s[lo])<=int(r['min'])<=int(r['max'])<=int(s[hi]),r
        aggregate+=1
    old=json.loads(Path('/data/zkie/zkie-step42203-evidence/fixtures/cases.json').read_text());new=json.loads((e/'fixtures/cases.json').read_text());assert new[:429]==old
    for i in range(4):
        w=json.loads((e/f'cases/worker-{i}.json').read_text());assert w['source_sha']=='1410cd0e9ed13b4712a0577a68e65058e7c3eb78'
    dump(e/'aggregate/result-checks.json',dict(channel_interval_checks=checks,aggregate_interval_checks=aggregate,original429_records_exact=True,frozen_source_all_workers=True,note='numeric functional checks, not authentication or proof-system validation'))
if __name__=='__main__':main()
