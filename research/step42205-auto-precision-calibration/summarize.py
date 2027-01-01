"""Public aggregate tables only; private token/weight/activation arrays stay remote."""
import sys,json,csv,collections,argparse,gzip,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.dataset import dump
from common.gpt2 import sha

def write(path,rows):
    rows=list(rows)
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser()
    for k in ['cases','configs','previous','out']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    metric=[];layer=[];range_groups={};channel_groups={};viol=[];audit=[];workers=[]
    cases=sorted(a.cases.glob('*/summary.json'));assert len(cases)==429,len(cases)
    splitcounts=collections.Counter();manifest_sha=sha(a.configs/'manifest.json')
    for file in cases:
        z=json.loads(file.read_text());name=z['case'];split=z['split'];splitcounts[split]+=1
        assert z['config_manifest_sha']==manifest_sha
        prior=json.loads((a.previous/name/'summary.json').read_text());assert z['token_sha']==prior['token_sha']
        for mode,result in z['modes'].items():
            for ref in ['fp32','fixed','unrotated']:
                m=result[ref];metric.append(dict(case=name,split=split,length=z['length'],mode=mode,reference=ref,**{k:v for k,v in m.items() if not isinstance(v,dict)},top10=m['topk_overlap']['10']))
            for r in result['layers']:
                for target in ['fp32','ln1_output','ln2_output','attention_probability']:
                    layer.append(dict(case=name,split=split,mode=mode,layer=r['layer'],comparison=target,**r[target]))
            for r in result['ranges']:
                key=(mode,split,r['layer'],r['stage']);g=range_groups.setdefault(key,dict(mode=mode,split=split,layer=r['layer'],stage=r['stage'],fraction_bits=r['fraction_bits'],min=r['min'],max=r['max'],maxabs=r['maxabs'],bits=r['bits'],cases=0,elements=0,beyond_center_cases=0,outside_elements=0,outside_signed22=0,worst_case=name))
                assert g['fraction_bits']==r['fraction_bits']
                if r['maxabs']>g['maxabs']:g['worst_case']=name
                for k in ['max','maxabs','bits']:g[k]=max(g[k],r[k])
                
                for q in ('p99','p999','p9999'):g[q+'_max_of_cases']=max(g.get(q+'_max_of_cases',0),r[q])
                g['min']=min(g['min'],r['min']);g['cases']+=1;g['elements']+=r['elements'];g['beyond_center_cases']+=r['beyond_center']
                for k in ['outside_elements','outside_signed22']:g[k]+=r.get(k,0)
                if r.get('outside_elements',0) or r.get('outside_signed22',0):viol.append(dict(case=name,split=split,mode=mode,**{k:v for k,v in r.items() if k!='shape'}))
            for r in result['audits']:audit.append(dict(case=name,split=split,mode=mode,**r))
            ch=json.loads((file.parent/f'{mode}-channels.json').read_text())
            for r in ch:
                for h in range(12):
                    for c in range(64):
                        key=(mode,split,r['layer'],r['kind'],h,c);lo=r['min'][h][c];hi=r['max'][h][c]
                        g=channel_groups.setdefault(key,dict(mode=mode,split=split,layer=r['layer'],kind=r['kind'],head=h,channel=c,fraction_bits=r['fraction_bits'],min=lo,max=hi,outside_cases=0,cases=0))
                        g['min']=min(g['min'],lo);g['max']=max(g['max'],hi);g['cases']+=1;b=27 if r['kind']=='v' else 28;g['outside_cases']+=lo<-(1<<b) or hi>=(1<<b)
        # Archived fixed controls, never relabelled as fresh runs.
        for mode in ['unrotated','r1','r1r2r3']:
            m=prior['modes'][mode]['fp32'];metric.append(dict(case=name,split=split,length=z['length'],mode='fixed_'+mode,reference='fp32',**{k:v for k,v in m.items() if not isinstance(v,dict)},top10=m['topk_overlap']['10']))
    assert splitcounts=={'calibration':24,'old_holdout':357,'new_holdout':48}
    write(a.out/'case-metrics.csv',metric);write(a.out/'layer-errors.csv',layer);write(a.out/'tensor-ranges.csv',range_groups.values());write(a.out/'channel-ranges.csv',channel_groups.values());write(a.out/'violations.csv',viol);write(a.out/'audits.csv',audit)
    grouped=[]
    for split in ['all','calibration','old_holdout','new_holdout']:
        for mode in sorted({r['mode'] for r in metric}):
            for ref in ['fp32','fixed','unrotated']:
                rs=[r for r in metric if r['mode']==mode and r['reference']==ref and (split=='all' or r['split']==split)]
                if not rs:continue
                g=dict(split=split,mode=mode,reference=ref,cases=len(rs),top1=sum(r['top1_agrees'] for r in rs),max_error=max(r['max'] for r in rs))
                for k in ['mae','rmse','signed_mean','centered_rmse','probability_tv','top10']:g[k]=float(np.mean([r[k] for r in rs]))
                grouped.append(g)
    write(a.out/'metrics-summary.csv',grouped)
    cfg=json.loads((a.configs/'config.json').read_text());ports=[]
    for l in cfg['layers']:
        for kind,p in zip('qkv',l['ports']):ports.append(dict(mode=l['mode'],layer=l['layer'],kind=kind,**{k:v for k,v in p.items() if k!='attempts'},**{'derived_'+k:v for k,v in l['derived'].items()}))
    write(a.out/'port-config.csv',ports)
    for i in range(4):workers.append(json.loads((a.cases/f'worker-{i}.json').read_text()))
    failures={k:sum(not r[k] for r in audit) for k in ['score_fits_natural','c_fits','delta_nonpositive','masked_sentinel_zero_index','causal_zero']}
    failures['row_tolerance']=sum(r['row_sum_deviation']>r['row_tolerance'] for r in audit)
    dump(a.out/'summary.json',dict(cases=429,modes=2,blocks=429*24,splits=dict(splitcounts),config_manifest_sha=manifest_sha,workers=workers,audit_failures=failures,metrics=grouped,violations=len(viol),source_scope='numeric research; archived fixed controls are reused, not rerun',metric_weighting='equal per case, last effective-token full-vocabulary logits',padding_scope='effective-length numeric inference; causal future zeros checked; no new compiled-bucket proof/padding run'))
    # Aggregate-only export; no raw tokens/weights/logits/hidden states.
    public=a.out/'public';public.mkdir(exist_ok=True);checks={}
    for p in a.out.glob('*.csv'):
        raw=p.read_bytes();dest=public/(p.name+'.gz');dest.write_bytes(gzip.compress(raw,mtime=0));checks[p.name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),compressed_bytes=dest.stat().st_size)
    dump(public/'csv-manifest.json',checks)
if __name__=='__main__':main()
