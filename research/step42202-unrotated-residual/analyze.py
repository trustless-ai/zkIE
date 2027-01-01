#!/usr/bin/env python3
"""Aggregate frozen numerical evidence; never changes inference or constraints."""
from shared import *
import argparse,csv,gzip,io,collections
from capacity import rescale_check

def write_csv(path,rows):
    if not rows:return
    keys=list(rows[0]);f=io.StringIO();w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    if str(path).endswith('.gz'):
        with open(path,'wb') as out:
            with gzip.GzipFile(filename='',mode='wb',fileobj=out,mtime=0) as z:z.write(f.getvalue().encode())
    else:Path(path).write_text(f.getvalue())

def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    cases=json.loads((a.evidence/'fixtures/cases.json').read_text());allranges=[];metricrows=[];checks=[];groups=collections.defaultdict(list);extrema={};conversion=[];manif=[]
    for case in cases:
        d=a.evidence/'final-cases'/case['name'];s=json.loads((d/'summary.json').read_text());name=case['name'];group=case['group']
        pop='historical9' if case['historical'] else ('paired72' if group=='paired' else 'base300')
        assert len(s['checks'])==12 and all(v['hidden_exact'] and v['residual1_exact'] and v['residual2_exact'] for v in s['checks'])
        checks.append(dict(case=name,population=pop,tokens=s['length'],checked_blocks=12,checked_hidden_elements=sum(v['elements'] for v in s['checks']),both_residuals_exact=True,original_logits_exact=True,seconds=s['seconds']))
        first=np.load(d/'block11-q15.npy',mmap_mode='r')[0]
        for f,m in s['metrics'].items():
            assert np.array_equal(np.load(d/f'block11-q{f}.npy',mmap_mode='r')[0],first), 'causal token0 precision invariance'
            for ref,vs in [('fp32',m['fp32']),('original_integer',m['original_integer'])]:
                row=dict(case=name,population=pop,group=group,length=s['length'],prob_bits=int(f),reference=ref,
                    **{k:vs[k] for k in ['mae','rmse','signed_mean','centered_rmse','max','p99','p999','probability_tv','top1_agrees','top1_candidate','top1_reference']},
                    top5=vs['topk_overlap']['5'],top10=vs['topk_overlap']['10'],top50=vs['topk_overlap']['50'],changed_final_hidden=m['changed_hidden_elements'])
                metricrows.append(row);groups[(pop,int(f),ref)].append(row)
        for r in s['ranges']:
            if r['stage']=='softmax.row_sum':
                bucket=next(t for t in [16,64,512,1024] if t>=s['length'])
                target=1<<r['fraction_bits'];tol=(2*target+16383)//16384+bucket
                assert 0<=r['min']<=r['max']<=target and target-r['min']<=tol, 'normalization budget'
            row=dict(case=name,population=pop,**r);row['shape']='x'.join(map(str,row['shape']));allranges.append(row)
            key=(r['variant'],r['layer'],r['stage'])
            if key not in extrema:extrema[key]=dict(variant=r['variant'],layer=r['layer'],stage=r['stage'],fraction_bits=r['fraction_bits'],min=r['min'],min_case=name,max=r['max'],max_case=name,signed_bits=r['signed_bits'],exceeds_center_cases=0,exceeds_i64_cases=0,exceeds_signed25_elements=0,max_case_p99=r['p99'],max_case_p999=r['p999'],max_case_p9999=r['p9999'])
            e=extrema[key]
            if r['min']<e['min']:e['min']=r['min'];e['min_case']=name
            if r['max']>e['max']:e['max']=r['max'];e['max_case']=name
            e['signed_bits']=max(e['signed_bits'],r['signed_bits']);e['exceeds_center_cases']+=int(r['beyond_center']);e['exceeds_i64_cases']+=int(r['beyond_i64']);e['exceeds_signed25_elements']+=r['beyond_signed25'] or 0
            for q in ['p99','p999','p9999']:e['max_case_'+q]=max(e['max_case_'+q],r[q])
            if r['stage'] in ['attention_projection','projection']:
                chk=rescale_check(max(-r['min'],r['max']),r['fraction_bits']-12)
                conversion.append(dict(case=name,layer=r['layer'],prob_bits=r['variant'],stage=r['stage'],kind='sample-only configuration diagnostic; not static premise',**chk))
        manif.append(dict(case=name,summary_sha256=sha(d/'summary.json'),old_logits_sha256=s['archive_logits_sha256'],fp32_sha256=s['fp32_logits_sha256'],token_sha256=s['tokens_sha256'],new_logits={f:sha(d/f'logits-q{f}.npy') for f in [12,13,14,15]}))
    sample_contracts=[]
    for key,e in sorted(extrema.items()):
        stage=e['stage'];width={'input':25,'shared':25,'output':25,'q':29,'k':29,'v':28}.get(stage)
        if width is not None:
            sample_contracts.append(dict(variant=e['variant'],layer=e['layer'],stage=stage,checked_signed_bits=width,min=e['min'],max=e['max'],sample_fits=-(1<<(width-1))<=e['min'] and e['max']<(1<<(width-1)),scope='sample only'))
        if stage.endswith('.radicand'):
            sample_contracts.append(dict(variant=e['variant'],layer=e['layer'],stage=stage,checked_unsigned_bits=58,min=e['min'],max=e['max'],sample_fits=0<=e['min'] and e['max']<(1<<58),scope='sample only'))
        if stage.endswith('.normalize_numerator'):assert e['min']>=-464943847 and e['max']<=464943847
        if stage.endswith('.normalized'):assert e['min']>=-113512 and e['max']<=113511
    dump(a.out/'sample-contracts.json',sample_contracts)
    guards=[]
    for key in sorted(set((r['layer'],r['prob_bits'],r['stage']) for r in conversion)):
        rr=[r for r in conversion if (r['layer'],r['prob_bits'],r['stage'])==key]
        guards.append(dict(layer=key[0],prob_bits=key[1],stage=key[2],cases=len(rr),max_sample_quotient_bits=max(r['quotient_bits'] for r in rr),
            dimension_guard_failed=sum(not r['dimension_guard'] for r in rr),centered_source_failed=sum(not r['centered_source'] for r in rr),linked_difference_failed=sum(not r['linked_difference_safe'] for r in rr),
            scope='sample-based diagnostic only, not a certified bound'))
    write_csv(a.out/'sample-guard-summary.csv',guards)
    summary=[]
    for (pop,f,ref),rows in sorted(groups.items()):
        v=dict(population=pop,prob_bits=f,reference=ref,cases=len(rows))
        for k in ['mae','rmse','signed_mean','centered_rmse','probability_tv','top5','top10','top50']:
            v[k+'_case_mean']=float(np.mean([r[k] for r in rows]))
        v['worst_logit_abs_error']=max(r['max'] for r in rows);v['top1_matches']=sum(r['top1_agrees'] for r in rows);v['changed_final_hidden']=sum(r['changed_final_hidden'] for r in rows);summary.append(v)
    write_csv(a.out/'case-metrics.csv',metricrows);write_csv(a.out/'metric-summary.csv',summary);write_csv(a.out/'range-extrema.csv',list(extrema.values()));write_csv(a.out/'case-stage-ranges.csv.gz',allranges)
    write_csv(a.out/'sample-rescale-guards.csv',conversion);write_csv(a.out/'exact-checks.csv',checks);dump(a.out/'case-manifest.json',manif)
    # Historical comparisons are frozen results, never extended to the372 cases.
    historical=list(csv.DictReader((ROOT/'research/step4220-rotated-layernorm/results/logits.csv').open()))
    write_csv(a.out/'historical-rotated-comparison.csv',historical)
    dump(a.out/'coverage.json',dict(cases=len(cases),blocks=12*len(cases),active_tokens=sum(len(x['tokens']) for x in cases),extra_final_block_variants=3*len(cases),
        old_hidden_elements=sum(c['checked_hidden_elements'] for c in checks),normalization_budget_checked=True,baseline_reused=sum(bool(json.loads((a.evidence/'final-cases'/v['name']/'summary.json').read_text())['baseline_reused_from']) for v in cases),residual_equality_elements=2*(sum(c['checked_hidden_elements'] for c in checks)+3*sum(len(x['tokens'])*768 for x in cases)),
        range_rows=len(allranges),final_vocab_comparisons=len(metricrows),source=sha(Path(__file__)),all_exact_checks=True,token0_exact_across_four_precisions=True,
        note='case quantiles use all elements with float64 interpolation/display; maxima of case quantiles are not pooled quantiles; no padded proof/model run'))
if __name__=='__main__':main()
