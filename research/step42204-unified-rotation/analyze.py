"""Aggregate frozen case evidence; quantiles retain their per-case meaning."""
from rotation import *
from common.dataset import dump,load_cases,token_sha
from common.gpt2 import sha
import argparse,csv,collections

def csv_write(path,rows):
    if not rows:raise ValueError('empty evidence')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cases',type=Path,required=True);ap.add_argument('--fixtures',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    fixtures=load_cases(a.fixtures/'cases.json');metrics=[];ranges={};layers=[];audits=[];channels={};manifest=[];contracts=[];config_hashes=set()
    for case in fixtures:
        folder=a.cases/case['name'];p=folder/'summary.json';d=json.loads(p.read_text());assert d['case']==case['name'];assert d['length']==len(case['tokens']) and d['split']==case['split'] and d['token_sha']==token_sha(case['tokens']);config_hashes.add(d['config_manifest_sha']);manifest.append(dict(case=case['name'],summary_sha=sha(p),seconds=d['seconds']))
        for mode,r in d['modes'].items():
            for ref in ['fp32','baseline','fused_fp32','fused_baseline','fused_vs_tied']:
                m=r[ref];metrics.append(dict(case=case['name'],split=case['split'],group=case['group'],length=len(case['tokens']),mode=mode,reference=ref,**{k:m[k] for k in ['mae','rmse','signed_mean','centered_rmse','max','p99','p999','probability_tv','top1_agrees']},top10_overlap=m['topk_overlap']['10']))
            for row in r['ranges']:
                key=(mode,case['split'],row['layer'],row['stage']);v=ranges.setdefault(key,dict(mode=mode,split=case['split'],layer=row['layer'],stage=row['stage'],fraction_bits=row['fraction_bits'],cases=0,elements=0,min=row['min'],max=row['max'],maxabs=0,bits=0,center_fail_cases=0,max_case_p99=0.,max_case_p999=0.,max_case_p9999=0.))
                v['cases']+=1;v['elements']+=row['elements'];v['min']=min(v['min'],row['min']);v['max']=max(v['max'],row['max']);v['maxabs']=max(v['maxabs'],row['maxabs']);v['bits']=max(v['bits'],row['bits']);v['center_fail_cases']+=int(row['beyond_center'])
                for q in ['p99','p999','p9999']:v['max_case_'+q]=max(v['max_case_'+q],row[q])
            for li in range(12):
                by={x['stage']:x for x in r['ranges'] if x['layer']==li}
                contract=dict(case=case['name'],split=case['split'],mode=mode,layer=li)
                for kind in 'qkv':
                    x=by[kind];b=27 if kind=='v' else 28
                    contract[kind+'_fits']=x['min']>=-(1<<b) and x['max']<(1<<b)
                for b in [21,22]:
                    contract['residual_signed'+str(b)]=all(by[n]['min']>=-(1<<(b-1)) and by[n]['max']<(1<<(b-1)) for n in ['input','shared','output'])
                contracts.append(contract)
            for l in r['layers']:
                for ref in ['fp32','unrotated_integer','ln1_output','ln2_output','attention_probability']:
                    layers.append(dict(case=case['name'],split=case['split'],mode=mode,layer=l['layer'],reference=ref,**l[ref]))
            for v in r['audits']:audits.append(dict(case=case['name'],mode=mode,**v))
            arr=np.load(folder/f'{mode}-channels.npz')['stats']
            assert arr.shape==(12,3,768,5)
            for layer in range(12):
                for kind in range(3):
                    for ch in range(768):
                        key=(mode,case['split'],layer,kind,ch);x=arr[layer,kind,ch];v=channels.setdefault(key,dict(mode=mode,split=case['split'],layer=layer,kind='qkv'[kind],head=ch//64,channel=ch%64,min=int(x[0]),max=int(x[1]),exceed_cases=0,max_case_p99=0.,max_case_p999=0.,max_case_p9999=0.))
                        v['min']=min(v['min'],int(x[0]));v['max']=max(v['max'],int(x[1]));b=27 if kind==2 else 28;v['exceed_cases']+=int(x[0]<-(1<<b) or x[1]>=(1<<b))
                        for j,q in enumerate(['p99','p999','p9999'],2):v['max_case_'+q]=max(v['max_case_'+q],float(x[j]))
    csv_write(a.out/'case-contracts.csv',contracts);csv_write(a.out/'case-metrics.csv',metrics);csv_write(a.out/'ranges.csv',list(ranges.values()));csv_write(a.out/'layer-errors.csv',layers);csv_write(a.out/'audits.csv',audits);csv_write(a.out/'channels.csv',list(channels.values()));csv_write(a.out/'case-manifest.csv',manifest)
    totals=[]
    for mode in MODES:
        for split in ['all','calibration','old_holdout','new_holdout']:
            for ref in ['fp32','baseline','fused_fp32','fused_baseline','fused_vs_tied']:
                rows=[r for r in metrics if r['mode']==mode and r['reference']==ref and (split=='all' or r['split']==split)]
                if not rows:continue
                v=dict(mode=mode,split=split,reference=ref,cases=len(rows))
                for k in ['mae','rmse','signed_mean','centered_rmse','probability_tv','top1_agrees','top10_overlap']:v['mean_case_'+k]=float(np.mean([r[k] for r in rows]))
                v['max_error']=max(r['max'] for r in rows);totals.append(v)
    csv_write(a.out/'metrics.csv',totals)
    assert len(config_hashes)==1, 'mixed frozen configurations'
    dump(a.out/'completion.json',dict(config_manifest_sha=next(iter(config_hashes)),cases=len(fixtures),modes=MODES,source_sha=__import__('subprocess').check_output(['git','rev-parse','HEAD'],text=True).strip(),fixtures_sha=sha(a.fixtures/'cases.json'),quantile_note='max of per-case quantiles, not pooled token quantiles',metrics_note='case-weighted averages, not pooled RMSE',files={p.name:sha(p) for p in a.out.glob('*.csv')}))
if __name__=='__main__':
    import json
    main()
