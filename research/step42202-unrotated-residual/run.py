#!/usr/bin/env python3
"""Reordered complete integer model + unchanged-prefix last-layer candidates."""
from shared import *
import argparse,time,platform,subprocess,resource

class Observer:
    def __init__(self):self.rows=[];self.layer=0;self.variant=15
    def __call__(self,name,x,f):
        x=np.asarray(x);lo,hi=int(x.min()),int(x.max());ab=np.abs(x.astype(np.float64)).ravel()
        q=np.quantile(ab,[.99,.999,.9999])
        self.rows.append(dict(layer=self.layer,variant=self.variant,stage=name,fraction_bits=f,elements=x.size,
            shape=list(x.shape),min=lo,max=hi,p99=float(q[0]),p999=float(q[1]),p9999=float(q[2]),signed_bits=c.bits(lo,hi),
            beyond_i64=lo<-(1<<63) or hi>=(1<<63),beyond_center=lo<-c.CENTER or hi>c.CENTER,
            beyond_signed25=int(np.count_nonzero((x<-(1<<24))|(x>=(1<<24)))) if f==12 else None))

def archive(case):
    d=Path(case['archive'])
    if case['historical']:
        hidden=np.stack([np.load(d/f'hidden-{i}.npy') for i in range(12)])
    else:hidden=np.load(d/'hidden-q12.npy',mmap_mode='r')
    return hidden,np.load(d/'logits-q24.npy').reshape(-1),np.load(d/'logits-fp32.npy').reshape(-1)

def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--fixtures',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--baseline-cache',type=Path);p.add_argument('--gelu-table',type=Path,required=True);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--only',default='');a=p.parse_args()
    assert sha(a.snapshot/'model.safetensors')==c.WEIGHTS_SHA
    import torch,transformers
    from transformers import GPT2Model
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    model=GPT2Model.from_pretrained(str(a.snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval()
    state=model.state_dict();params=[c.parameters(state,i) for i in range(12)]
    wte=c.quantize(state['wte.weight'].numpy());wpe=c.quantize(state['wpe.weight'].numpy());gf=c.quantize(state['ln_f.weight'].numpy());bf=c.quantize(state['ln_f.bias'].numpy())
    exp={f:np.fromfile(a.fixtures/f'exp-q14-q{f}.i64le',dtype='<i8') for f in [12,13,14,15]};gt=np.fromfile(a.gelu_table,dtype='<i8')
    cases=json.loads((a.fixtures/'cases.json').read_text());a.out.mkdir(parents=True,exist_ok=True)
    for index,case in enumerate(cases):
        if index%a.shards!=a.shard or (a.only and case['name'] not in a.only.split(',')):continue
        out=a.out/case['name'];out.mkdir(exist_ok=True)
        if (out/'summary.json').exists():
            raise RuntimeError('completed case exists: explicit evidence review required before reuse')
        start=time.monotonic();ids=case['tokens'];oldhidden,oldlogits,fp=archive(case)
        x=c.add(wte[ids],wpe[:len(ids)]);obs=Observer();checks=[];metrics_out={};hashes={}
        cache=a.baseline_cache/case['name'] if a.baseline_cache else None
        cached=None
        if cache and (cache/'summary.json').exists():
            cached=json.loads((cache/'summary.json').read_text())
            assert cached['tokens_sha256']==hashlib.sha256(np.array(ids,dtype='<i8').tobytes()).hexdigest()
            assert np.array_equal(np.load(cache/'logits-q15.npy'),oldlogits)
            hashes={str(i):hashlib.sha256(np.asarray(oldhidden[i],dtype='<i8').tobytes()).hexdigest() for i in range(12)}
            assert hashes==cached['hidden_hashes']
            checks=cached['checks'];assert len(checks)==12 and all(v['hidden_exact'] and v['residual1_exact'] and v['residual2_exact'] for v in checks)
            obs.rows=[v for v in cached['ranges'] if v['variant']==15]
            prefix=oldhidden[10].copy();x=oldhidden[11].copy()
            metrics_out['15']=cached['metrics']['15']
            np.save(out/'logits-q15.npy',oldlogits);np.save(out/'block11-q15.npy',x)
            print('reuse verified Q15 baseline',case['name'],flush=True)
        else:
            for layer in range(12):
                obs.layer=layer
                if layer==11:prefix=x.copy()
                x,st=block(x,params[layer],exp[15],gt,obs)
                assert np.array_equal(x,oldhidden[layer]),f'old hidden mismatch {case["name"]} block{layer}'
                checks.append(dict(layer=layer,elements=int(x.size),hidden_exact=True,residual1_exact=True,residual2_exact=True))
                hashes[str(layer)]=hashlib.sha256(np.asarray(x,dtype='<i8').tobytes()).hexdigest()
                del st
        for f in ([14,13,12] if cached else [15,14,13,12]):
            if f!=15:
                obs.variant=f;obs.layer=11;x,st=block(prefix,params[11],exp[f],gt,obs,prob_bits=f);del st
            obs.layer=12
            last=c.layer_norm(x[-1:],gf,bf,'final_ln',obs);obs('final_ln.output',last,12)
            logits=c.matmul(last,wte.T)[0];obs('logits',logits,24)
            if f==15:assert np.array_equal(logits,oldlogits),'old logits mismatch'
            np.save(out/f'logits-q{f}.npy',logits);np.save(out/f'block11-q{f}.npy',x)
            metrics_out[str(f)]=dict(fp32=metrics.summary(logits.astype(float)/2**24,fp),original_integer=metrics.summary(logits.astype(float)/2**24,oldlogits.astype(float)/2**24),
                changed_hidden_elements=int(np.count_nonzero(x!=oldhidden[11])),hidden_delta=metrics.errors((x-oldhidden[11]).astype(float)/4096))
        dump(out/'summary.json',dict(name=case['name'],group=case['group'],length=len(ids),tokens_sha256=hashlib.sha256(np.array(ids,dtype='<i8').tobytes()).hexdigest(),
            seconds=time.monotonic()-start,checks=checks,hidden_hashes=hashes,metrics=metrics_out,ranges=obs.rows,
            baseline_reused_from=str(cache) if cached else None,baseline_cached_summary_sha256=sha(cache/'summary.json') if cached else None,archive=case['archive'],archive_logits_sha256=sha(Path(case['archive'])/'logits-q24.npy'),fp32_logits_sha256=sha(Path(case['archive'])/'logits-fp32.npy')))
        print('done',case['name'],len(ids),round(time.monotonic()-start,3),flush=True)
    dump(a.out/f'worker-{a.shard}.json',dict(shard=a.shard,shards=a.shards,python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,transformers=transformers.__version__,
        source_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),weights_sha256=c.WEIGHTS_SHA,cases_sha256=sha(a.fixtures/'cases.json'),
        sources={str(v.relative_to(ROOT)):sha(v) for v in [Path(__file__),Path(__file__).with_name('shared.py'),ROOT/'research/common/numeric.py',ROOT/'research/step4218-numeric-census/census.py']},threads=1,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':main()
