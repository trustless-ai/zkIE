"""Aggregate completed research, never select or change a frozen parameter."""
import sys,json,csv,collections,argparse,gzip,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.dataset import dump
from common.gpt2 import sha,bits
from common.capacity import rescale_admission
from capacity import write

def cohort(z):
    if z['split']=='calibration':return 'calibration'
    if z['cohort']=='long_holdout':return 'long_holdout'
    return 'historical_holdout'

def main():
    ap=argparse.ArgumentParser()
    for k in ('cases','configs','fixtures','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    expected=json.loads((a.fixtures/'cases.json').read_text());files=sorted(a.cases.glob('*/summary.json'));assert len(files)==len(expected)==477
    expected={v['name']:v for v in expected};mh=sha(a.configs/'manifest.json')
    metrics=[];layer_errors=[];ranges={};channels={};violations=[];audits=[];empirical=[];counts=collections.Counter()
    for f in files:
        z=json.loads(f.read_text());name=z['case'];split=cohort(z);counts[split]+=1
        assert z['config_manifest_sha']==mh and z['length']==len(expected[name]['tokens'])
        for mode,r in z['modes'].items():
            for ref in ('fp32','fixed'):
                m=r[ref]
                if m is not None:metrics.append(dict(case=name,cohort=split,original_split=z['split'],length=z['length'],mode=mode,reference=ref,**{k:v for k,v in m.items() if not isinstance(v,dict)},top10=m['topk_overlap']['10']))
            for row in r['layers']:
                for target in ('fp32','ln1_output','ln2_output','attention_probability'):layer_errors.append(dict(case=name,cohort=split,mode=mode,layer=row['layer'],comparison=target,**row[target]))
            for row in r['ranges']:
                key=(mode,split,row['layer'],row['stage']);g=ranges.setdefault(key,dict(mode=mode,cohort=split,layer=row['layer'],stage=row['stage'],fraction_bits=row['fraction_bits'],min=row['min'],max=row['max'],maxabs=row['maxabs'],bits=row['bits'],cases=0,elements=0,beyond_center_cases=0,outside_elements=0,outside_signed22=0,worst_case=name))
                assert row['fraction_bits']==g['fraction_bits']
                if row['maxabs']>g['maxabs']:g['worst_case']=name
                g['min']=min(g['min'],row['min']);g['max']=max(g['max'],row['max']);g['maxabs']=max(g['maxabs'],row['maxabs']);g['bits']=max(g['bits'],row['bits']);g['cases']+=1;g['elements']+=row['elements'];g['beyond_center_cases']+=row['beyond_center']
                for k in ('outside_elements','outside_signed22'):g[k]+=row.get(k,0)
                for k in ('p99','p999','p9999'):g[k+'_max_of_cases']=max(g.get(k+'_max_of_cases',0),row[k])
                if row['stage'] in ('attention_projection','projection'):
                    empirical.append(dict(case=name,cohort=split,mode=mode,layer=row['layer'],stage=row['stage'],observed_min=row['min'],observed_max=row['max'],**rescale_admission(row['min'],row['max'],row['fraction_bits']-12)))
            for row in r['audits']:audits.append(dict(case=name,cohort=split,mode=mode,**row))
            for row in json.loads((f.parent/f'{mode}-violations.json').read_text()):violations.append(dict(case=name,cohort=split,mode=mode,**row))
            for row in json.loads((f.parent/f'{mode}-channels.json').read_text()):
                for h in range(12):
                    for c in range(64):
                        key=(mode,split,row['layer'],row['kind'],h,c);lo=row['min'][h][c];hi=row['max'][h][c];n=row['outside_elements'][h][c]
                        g=channels.setdefault(key,dict(mode=mode,cohort=split,layer=row['layer'],kind=row['kind'],head=h,channel=c,fraction_bits=row['fraction_bits'],min=lo,max=hi,cases=0,outside_cases=0,outside_elements=0))
                        g['min']=min(g['min'],lo);g['max']=max(g['max'],hi);g['cases']+=1;g['outside_cases']+=n>0;g['outside_elements']+=n
    assert counts==dict(calibration=48,historical_holdout=405,long_holdout=24)
    grouped=[]
    for split in ('all','calibration','historical_holdout','long_holdout'):
        for mode in ('r1','r1r2','r1r2r3'):
            for ref in ('fp32','fixed'):
                rs=[r for r in metrics if r['mode']==mode and r['reference']==ref and (split=='all' or r['cohort']==split)]
                if not rs:continue
                grouped.append(dict(cohort=split,mode=mode,reference=ref,cases=len(rs),top1=sum(r['top1_agrees'] for r in rs),max_error=max(r['max'] for r in rs),**{k:float(np.mean([r[k] for r in rs])) for k in ('mae','rmse','signed_mean','centered_rmse','probability_tv','top10')}))
    cfg=json.loads((a.configs/'config.json').read_text());ports=[]
    for l in cfg['layers']:
        for kind,p in zip('qkv',l['ports']):ports.append(dict(mode=l['mode'],layer=l['layer'],kind=kind,**{k:v for k,v in p.items() if k!='attempts'},**{'derived_'+k:v for k,v in l['derived'].items()}))
    for name,rows in [('case-metrics',metrics),('metrics-summary',grouped),('layer-errors',layer_errors),('tensor-ranges',ranges.values()),('channel-ranges',channels.values()),('violations',violations),('audits',audits),('observed-rescale',empirical),('port-config',ports)]:write(a.out/(name+'.csv'),list(rows))
    if not violations:(a.out/'violations.csv').write_text('case,cohort,mode,layer,kind,head,token,channel,value,fraction_bits,target_bits\n')
    fails={k:sum(not r[k] for r in audits) for k in ('score_fits_natural','c_fits','delta_nonpositive','masked_sentinel_zero_index','causal_zero')};fails['row_tolerance']=sum(r['row_sum_deviation']>r['row_tolerance'] for r in audits)
    workers=[json.loads((a.cases/f'worker-{i}.json').read_text()) for i in range(4)]
    dump(a.out/'summary.json',dict(cases=len(files),modes=3,blocks=len(files)*36,cohorts=dict(counts),config_manifest_sha=mh,metrics=grouped,audit_failures=fails,violating_elements=len(violations),workers=workers,scope='effective-length integer inference, not compiled inactive padding or production proof; equal case weighting of final effective-token vocabulary metrics; original historical data was previously observed in research'))
    public=a.out/'public';public.mkdir(exist_ok=True);checks={}
    for p in a.out.glob('*.csv'):
        data=p.read_bytes();dest=public/(p.name+'.gz');dest.write_bytes(gzip.compress(data,mtime=0));checks[p.name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),compressed_bytes=dest.stat().st_size)
    dump(public/'csv-manifest.json',checks)
if __name__=='__main__':main()
