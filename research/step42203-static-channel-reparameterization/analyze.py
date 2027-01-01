from shared import *
import argparse,csv,collections,gzip
from fractions import Fraction

def metric_row(values):
    # The shared metrics API stores overlaps in a nested, string-keyed map.
    return {**{k:v for k,v in values.items() if k!='topk_overlap'},
            **{f'top{k}':values['topk_overlap'][str(k)] for k in [5,10,50]}}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--evidence',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cases=json.loads((a.evidence/'fixtures/cases.json').read_text());metrics_rows=[];ranges={};channels={};case_meta=[];configrows=[];feasibility=[];numeric_contracts=[];changed=collections.Counter();exact=collections.Counter()
    frozen_hashes={m:sha(a.evidence/'configs'/f'{m}.json') for m in MODES[1:]}
    assert len(cases)==429 and len({tuple(v['tokens']) for v in cases})==429
    fresh=[v for v in cases if v['split']=='new_holdout'];old=[v for v in cases if v['split']!='new_holdout']
    first_new={v['tokens'][0] for v in fresh};first_old={v['tokens'][0] for v in old}
    assert len(fresh)==48 and len(first_new)==48 and first_new.isdisjoint(first_old)
    calibration_names={v['name'] for v in cases if v['split']=='calibration'}
    assert len(calibration_names)==24
    for mode in MODES[1:]:
        path=a.evidence/'configs'/f'{mode}.json';cfg=json.loads(path.read_text())
        assert set(cfg['calibration_cases'])==calibration_names and cfg['cases_sha']==sha(a.evidence/'fixtures/cases.json')
        for layer,row in enumerate(cfg['layers']):
            if 'calibration_before' in row:
                before=row['calibration_before']
                for j in range(768):
                    ql,qh=before['min'][0][j],before['max'][0][j];kl=before['min'][1][j]-row['center_q24'][j];kh=before['max'][1][j]-row['center_q24'][j]
                    lower=max([Fraction(0)]+([Fraction(-kl,M)] if kl<0 else [])+([Fraction(kh,M-1)] if kh>0 else []))
                    uppers=([Fraction(M,-ql)] if ql<0 else [])+([Fraction(M-1,qh)] if qh>0 else [])
                    upper=min(uppers) if uppers else None
                    if ql < -M or qh >= M or kl < -M or kh >= M or row['d'][j]!=1:
                        feasibility.append(dict(mode=mode,layer=layer,head=j//64,channel=j%64,q_min=ql,q_max=qh,centered_k_min=kl,centered_k_max=kh,exact_symmetric_product=max(abs(ql),abs(qh))*max(abs(kl),abs(kh)),symmetric_possible=max(abs(ql),abs(qh))*max(abs(kl),abs(kh))<=M*M,exact_signed_scale_lower=str(lower),exact_signed_scale_upper=str(upper),continuous_signed_feasible=upper is None or lower<=upper,free_center_scale_lower=str(Fraction(kh-kl,2*M-1)),free_center_continuous_feasible=upper is None or Fraction(kh-kl,2*M-1)<=upper,chosen_d=row['d'][j],scope='calibration ideal continuous interval, before quantization'))
            for j in range(768):configrows.append(dict(mode=mode,layer=layer,head=j//64,channel=j%64,center_q24=row['center_q24'][j],q_scale=row['d'][j],k_scale=1/row['d'][j],v_scale=row['e'][j],wo_scale=1/row['e'][j],config_sha=sha(path)))
    for case in cases:
        p=a.evidence/'cases'/case['name'];s=json.loads((p/'summary.json').read_text());case_meta.append(dict(case=case['name'],split=case['split'],length=case['length'],summary_sha=sha(p/'summary.json'),seconds=s['seconds']))
        assert s['configs']==frozen_hashes and set(s['modes'])==set(MODES)
        for mode,result in s['modes'].items():
            for ref in ['fp32','baseline']:metrics_rows.append(dict(case=case['name'],split=case['split'],group=case['group'],length=case['length'],mode=mode,reference=ref,**metric_row(result[ref])))
            changed[mode]+=sum(v['changed'] for v in result['hidden_differences']);exact[mode]+=sum(v['valid_elements'] for v in result['translation_checks'])
            bucket=next(b for b in [16,64,512,1024] if b>=case['length'])
            by_layer={layer:{r['stage']:r for r in result['ranges'] if r['layer']==layer} for layer in range(12)}
            for layer,stages in by_layer.items():
                row=stages['softmax.row_sum'];target=1<<row['fraction_bits'];tau=(2*target+(1<<14)-1)//(1<<14)+bucket
                score=stages['score'];cc=stages['softmax.c'];b=1<<62
                delta_max=max(v['max'] for k,v in stages.items() if k.startswith('softmax.delta.head'))
                numeric_contracts.append(dict(case=case['name'],split=case['split'],mode=mode,layer=layer,bucket=bucket,probability_bits=row['fraction_bits'],row_sum_min=row['min'],row_sum_max=row['max'],normalization_tolerance=tau,normalization_fits=row['min']>=target-tau and row['max']<=target,score_min=score['min'],score_max=score['max'],score_contract=score['min']>=-b and score['max']<=b,c_min=cc['min'],c_max=cc['max'],c_contract=cc['min']>=-b and cc['max']<=b+(1<<55),valid_delta_max=delta_max,delta_nonpositive=delta_max<=0))
            for r in result['ranges']:
                key=(mode,case['split'],r['layer'],r['stage']);v=ranges.setdefault(key,dict(min=r['min'],max=r['max'],fraction_bits=r['fraction_bits'],cases=0,beyond_center=0))
                v['min']=min(v['min'],r['min']);v['max']=max(v['max'],r['max']);v['cases']+=1;v['beyond_center']+=r['beyond_center']
            stats=np.load(p/(mode+'-channels.npz'))['stats'];key=(mode,case['split'])
            if key not in channels:channels[key]=stats.copy()
            else:
                channels[key][...,0]=np.minimum(channels[key][...,0],stats[...,0]);channels[key][...,1:]=np.maximum(channels[key][...,1:],stats[...,1:])
    for mode in MODES[1:]:
        frozen=json.loads((a.evidence/'configs'/f'{mode}.json').read_text())
        for layer,row in enumerate(frozen['layers']):
            replay=channels[(mode,'calibration')][layer]
            assert np.array_equal(replay[...,0],np.asarray(row['calibration_after']['min'])), 'frozen calibration replay minimum'
            assert np.array_equal(replay[...,1],np.asarray(row['calibration_after']['max'])), 'frozen calibration replay maximum'
    def write(name,rows):
        with (gzip.open(a.out/name,'wt') if name.endswith('.gz') else (a.out/name).open('w')) as f:w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    dataset=[];frequencies=[]
    for split in ['calibration','old_holdout','new_holdout']:
        selected=[v for v in cases if v['split']==split]
        for group in ['all']+sorted({v['group'] for v in selected}):
            subset=[v for v in selected if group=='all' or v['group']==group]
            dataset.append(dict(split=split,group=group,cases=len(subset),tokens=sum(v['length'] for v in subset),unique_first_ids=len({v['tokens'][0] for v in subset}),lengths=json.dumps(sorted({v['length'] for v in subset}))))
        for token_id,count in sorted(collections.Counter(v['tokens'][0] for v in selected).items()):frequencies.append(dict(split=split,first_token_id=token_id,cases=count))
    write('dataset-summary.csv',dataset);write('first-token-frequency.csv',frequencies)
    write('numeric-contracts.csv.gz',numeric_contracts)
    write('calibration-feasibility.csv',feasibility);write('case-metrics.csv',metrics_rows);write('case-manifest.csv',case_meta);write('config-channels.csv.gz',configrows)
    write('stage-ranges.csv',[dict(mode=k[0],split=k[1],layer=k[2],stage=k[3],**v,maxabs=max(abs(v['min']),abs(v['max'])),signed_bits=c.bits(v['min'],v['max'])) for k,v in ranges.items()])
    crow=[]
    for (mode,split),stats in channels.items():
        for layer in range(12):
            for kind,name in enumerate(['q','k','v']):
                limit=M if kind<2 else VM
                for j in range(768):
                    lo,hi,p99,p999,p9999=stats[layer,kind,j];crow.append(dict(mode=mode,split=split,layer=layer,kind=name,head=j//64,channel=j%64,min=int(lo),max=int(hi),maxabs=max(abs(int(lo)),abs(int(hi))),bits=c.bits(lo,hi),contract_fits=bool(lo>=-limit and hi<limit),max_case_p99=p99,max_case_p999=p999,max_case_p9999=p9999))
    write('channel-ranges.csv.gz',crow)
    summary=[]
    for mode in MODES:
        for split in ['calibration','old_holdout','new_holdout']:
            for ref in ['fp32','baseline']:
                r=[v for v in metrics_rows if v['mode']==mode and v['split']==split and v['reference']==ref]
                summary.append(dict(mode=mode,split=split,reference=ref,cases=len(r),**{k:float(np.mean([v[k] for v in r])) for k in ['mae','rmse','signed_mean','centered_rmse','probability_tv','top5','top10','top50']},top1_matches=sum(v['top1_agrees'] for v in r),max_error=max(v['max'] for v in r)))
    write('metric-summary.csv',summary)
    contracts=[]
    for mode in MODES:
        for split in ['calibration','old_holdout','new_holdout']:
            for kind in ['q','k','v']:
                r=[v for v in crow if v['mode']==mode and v['split']==split and v['kind']==kind];contracts.append(dict(mode=mode,split=split,kind=kind,violating_layer_channels=sum(not v['contract_fits'] for v in r),max_bits=max(v['bits'] for v in r),min=min(v['min'] for v in r),max=max(v['max'] for v in r)))
    write('contract-summary.csv',contracts)
    maskrows=[]
    for key,value in ranges.items():
        if key[3]!='softmax.c':continue
        b=1<<62;delta=-b-value['min'];grid=(delta+(1<<36))//(1<<37);index=max(0,grid+12*16384)
        maskrows.append(dict(mode=key[0],split=key[1],layer=key[2],c_min=value['min'],c_max=value['max'],c_contract=value['min']>=-b and value['max']<=b+(1<<55),masked_delta_max=delta,masked_grid_max=grid,masked_index_max=index,clipped_to_zero_endpoint=index==0,scope='active rows only; not inactive padding-row execution'))
    write('c-mask-diagnostics.csv',maskrows)
    dump(a.out/'coverage.json',dict(cases=len(cases),modes=MODES,new_first_ids=len(first_new),new_first_ids_disjoint_from_old=True,all_case_config_hashes_match_frozen=True,numeric_contract_failures={key:sum(not r[key] for r in numeric_contracts) for key in ['normalization_fits','score_contract','c_contract','delta_nonpositive']},frozen_calibration_ranges_replayed_exactly=True,blocks=len(cases)*12*len(MODES),changed_hidden_elements=dict(changed),checked_translation_probability_elements=dict(exact),scope='active numeric tensors; no production padded graph or proof',quantiles='maximum of per-case quantiles, not pooled quantiles'))
if __name__=='__main__':main()
