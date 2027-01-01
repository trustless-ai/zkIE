"""Read-only aggregation of frozen complete-model traces; no model mutation."""
from shared import *
import argparse,csv,collections

def csvwrite(path,rows):
    if not rows:return
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',type=Path,required=True);p.add_argument('--traces',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cases=json.loads(a.cases.read_text());channels=[];positions=[];samples=[];contrib=[];increments=[];first=[];bounds=[];arrays={}
    for mode in ['fp32','q12']:
        arrays[mode]=dict(lo=np.full((12,768),np.inf),hi=np.full((12,768),-np.inf),counts=np.zeros((12,768,4),dtype=np.int64),n=0)
    summaries=[]
    for case in cases:
        d=a.traces/case['name'];s=json.loads((d/'summary.json').read_text());summaries.append(s)
        for mode in ['fp32','q12']:
            raw=np.load(d/f'hidden-{mode}.npy');x=raw.astype(float)/(4096 if mode=='q12' else 1)
            for layer in range(12):
                for bucket,selection in [('all',x[layer]),('token0',x[layer,:1]),('later',x[layer,1:])]:
                    if not len(selection):continue
                    absx=np.abs(selection)
                    samples.append(dict(case=case['name'],group=case['group'],kind=case['kind'],first_id=case['first_id'],length=case['length'],mode=mode,layer=layer,position=bucket,min=float(selection.min()),max=float(selection.max()),abs_p99=float(np.quantile(absx,.99)),abs_p999=float(np.quantile(absx,.999)),abs_p9999=float(np.quantile(absx,.9999)),q12_required_bits=c.bits(int(np.floor(selection.min()*4096)),int(np.ceil(selection.max()*4096))),**{f'count_gt_{t}':int((absx>t).sum()) for t in THRESHOLDS}))
                for pos in range(len(x[layer])):
                    v=x[layer,pos];positions.append(dict(case=case['name'],kind=case['kind'],group=case['group'],mode=mode,layer=layer,position=pos,token_id=case['tokens'][pos],min=float(v.min()),max=float(v.max()),max_abs_channel=int(np.argmax(np.abs(v))),**{f'channel_{ch}':float(v[ch]) for ch in CHANNELS},**{f'count_gt_{t}':int((np.abs(v)>t).sum()) for t in THRESHOLDS}))
            if case['kind']=='base':
                r=arrays[mode];r['lo']=np.minimum(r['lo'],x.min(axis=1));r['hi']=np.maximum(r['hi'],x.max(axis=1));r['n']+=x.shape[1]
                for k,t in enumerate(THRESHOLDS):r['counts'][:,:,k]+=(np.abs(x)>t).sum(axis=1)
            first.append(dict(case=case['name'],mode=mode,first_id=case['first_id'],token0_sha256=hashlib.sha256(raw[:,0].tobytes()).hexdigest()))
        inc=np.load(d/'increments.npz');fi=inc['fraction_bits']
        for mode in ['fp32','integer']:
            z=inc[mode].astype(float)
            if mode=='integer':z=z/np.exp2(fi)[None,:,None,None]
            for layer in range(12):
                for pos in sorted(set([0,case['length']-1])):
                    for k,ch in enumerate(CHANNELS):
                        increments.append(dict(case=case['name'],mode=mode,layer=layer,position=pos,channel=ch,**{str(stage):float(z[layer,j,pos,k]) for j,stage in enumerate(inc['stages'])}))
        for mode in ['fp32','integer']:
            r=s['contribution'][mode]
            for top,t in r['top'].items():contrib.append(dict(case=case['name'],group=case['group'],first_id=case['first_id'],mode=mode,top=int(top),net=r['net'],sum_abs=r['sum_abs'],bias=r['bias'],cancellation=r['cancellation'],reconstruction_error=r['reconstruction_error'],fp32_bound=r['fp32_bound'],**{k:v for k,v in t.items() if k!='indices'},indices=';'.join(map(str,t['indices']))))
        for r in s['ranges']:bounds.append(dict(case=case['name'],**r))
    for mode,r in arrays.items():
        for l in range(12):
            for ch in range(768):channels.append(dict(mode=mode,layer=l,channel=ch,base_token_observations=r['n'],min=float(r['lo'][l,ch]),max=float(r['hi'][l,ch]),**{f'count_gt_{t}':int(r['counts'][l,ch,k]) for k,t in enumerate(THRESHOLDS)}))
    pairs=[]
    for j in range(12):
        rows={v['role']:v for v in cases if v.get('pair')==j};base=rows['anchor']
        for role in ['replace_suffix','repeat','extend_prefix']:
            for mode in ['fp32','q12']:
                x=np.load(a.traces/base['name']/f'hidden-{mode}.npy');y=np.load(a.traces/rows[role]['name']/f'hidden-{mode}.npy')
                n=64 if role=='extend_prefix' else 1;diff=np.abs(x[:,:n].astype(float)-y[:,:n].astype(float))
                pairs.append(dict(pair=j,role=role,mode=mode,positions=n,exact=bool(np.array_equal(x[:,:n],y[:,:n])),max_abs=float(diff.max()),changed=int(np.count_nonzero(diff)),diagnostic_tolerance_pass=bool(np.allclose(x[:,:n],y[:,:n],atol=.005,rtol=1e-5)) if mode=='fp32' else bool(np.array_equal(x[:,:n],y[:,:n]))))
                if mode=='q12' and np.any(diff):raise AssertionError('integer causal prefix mismatch')
    for name,rows in [('sample-ranges',samples),('channel-ranges',channels),('position-ranges',positions),('contributions',contrib),('increments',increments),('stage-integer-ranges',bounds),('causal-controls',pairs),('token0-hashes',first)]:csvwrite(a.out/(name+'.csv'),rows)
    dump(a.out/'summary.json',dict(cases=len(cases),base_cases=sum(v['kind']=='base' for v in cases),base_unique_first_ids=len(set(v['first_id'] for v in cases if v['kind']=='base')),total_tokens=sum(v['length'] for v in cases),thresholds_real_units=THRESHOLDS,integer_causal_checks=sum(v['mode']=='q12' for v in pairs),fp_diagnostic_tolerance=dict(atol=.005,rtol=1e-5,formal_bound=False,failures=sum(not v['diagnostic_tolerance_pass'] for v in pairs if v['mode']=='fp32')),fp_causal_max=max(v['max_abs'] for v in pairs if v['mode']=='fp32'),integer_contract_violations=sum(v['violations'] for s in summaries for v in s['contracts']),beyond_i64_stages=sum(v['beyond_i64'] for s in summaries for v in s['ranges']),largest_integer_bits=max(v['signed_bits'] for s in summaries for v in s['ranges']),mean_case_logit_mae=float(np.mean([s['logits'].get('mae',s['logits'].get('raw_mae',0)) for s in summaries]))))
if __name__=='__main__':main()
