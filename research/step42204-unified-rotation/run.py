"""Frozen full-model numerical entrypoint; all kernels imported from common."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from rotation import *
from common import numeric as c
from common.gpt2 import WEIGHTS_SHA,sha,capture,CENTER
from common.block import block
from common.dataset import load_cases,dump,token_sha
from common.metrics import summary,errors
from common.ranges import range_row,channel_stats
import argparse,json,time,subprocess,resource,platform,gc

class Observer:
    def __init__(self):self.layer=0;self.rows=[];self.channels=[];self.c=None
    def __call__(self,n,x,f):
        row=range_row(n,x,f);row['layer']=self.layer;self.rows.append(row)
        if n=='qkv':self.channels.append(channel_stats(x))
        if n=='softmax.c':self.c=x.copy()

def main():
    ap=argparse.ArgumentParser()
    for n in ['snapshot','fixtures','tables','configs','previous','out']:ap.add_argument('--'+n,type=Path,required=True)
    ap.add_argument('--shard',type=int,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    import torch,transformers
    from transformers import GPT2Model
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert sha(a.snapshot/'model.safetensors')==WEIGHTS_SHA
    manifest=json.loads((a.configs/'manifest.json').read_text())
    assert sha(a.fixtures/'cases.json')==manifest['cases_sha']
    for name,h in manifest['files'].items():assert sha(a.configs/name)==h,name
    params={m:[] for m in MODES}
    for m in MODES:
        for i in range(12):
            p=dict(np.load(a.configs/f'{m}-{i}.npz'));p.setdefault('g1',None);p.setdefault('b1',None);p.setdefault('g2',None);p.setdefault('b2',None)
            if 'bo_fraction_bits' in p:p['bo_fraction_bits']=int(p['bo_fraction_bits'])
            params[m].append(p)
    hi=dict(np.load(a.configs/'head.npz'));oh=dict(np.load(a.configs/'original-head.npz'))
    exp={f:np.fromfile(a.tables/f'exp-q14-q{f}.i64le',dtype='<i8') for f in [12,15]}
    gt=np.fromfile('/data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le',dtype='<i8')
    assert all(len(v)==196609 for v in exp.values()) and len(gt)==20481
    model=GPT2Model.from_pretrained(str(a.snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval()
    cases=load_cases(a.fixtures/'cases.json');indices=json.loads((a.configs/'shards.json').read_text())[a.shard]
    for idx in indices:
        case=cases[idx];ids=case['tokens'];dest=a.out/case['name'];dest.mkdir(exist_ok=True)
        assert not (dest/'summary.json').exists(),'refuse overwrite completed case'
        start=time.monotonic();native,_,fp=capture(model,ids)
        archived=a.previous/case['name'];np.testing.assert_array_equal(fp,np.load(archived/'fp32.npy'))
        baseline=np.load(archived/'baseline-logits.npy');np.save(dest/'fp32.npy',fp)
        results={};base_hidden=[]
        for mode in MODES:
            obs=Observer();h=oh if mode=='unrotated' else hi
            x=c.add(h['embedding'][ids],h['position'][:len(ids)]);layers=[];audits=[]
            for i,p in enumerate(params[mode]):
                obs.layer=i;f=12 if i==11 else 15
                x,st=block(x,p,exp[f],gt,obs,prob_bits=f,normalize=c.layer_norm if mode=='unrotated' else zero_rms)
                if mode=='unrotated':base_hidden.append(x.copy())
                expected=native[i]['block.output'][0].astype(np.float64)
                refbase=base_hidden[i].astype(float)/4096
                if mode!='unrotated':expected=rotate(expected);refbase=rotate(refbase)
                entry=dict(layer=i,fp32=errors(x.astype(float)/4096-expected),unrotated_integer=errors(x.astype(float)/4096-refbase))
                for label,stage in [('ln1','input'),('ln2','shared')]:
                    ref=native[i][label+'.input'][0].astype(float);norm=(ref-ref.mean(-1,keepdims=True))/np.sqrt(ref.var(-1,keepdims=True)+1e-5)
                    if mode!='unrotated':
                        target=rotate(norm);actual=st[label]
                    else:
                        target=native[i][label+'.output'][0];actual=st[label]
                    entry[label+'_output']=errors(actual.astype(float)/4096-target)
                pp=st['probability'].astype(float)/(1<<f);rp=native[i]['probability'][0]
                valid=np.tril_indices(len(ids));entry['attention_probability']=errors((pp-rp)[:,valid[0],valid[1]])
                entry['attention_max_row_tv']=float(.5*np.max(np.abs(pp-rp).sum(-1)))
                rowdev=int(np.max(np.abs(st['probability'].sum(-1)-(1<<f))))
                delta_nonpositive=all(r['max']<=0 for r in obs.rows if r['layer']==i and r['stage'].startswith('softmax.delta'))
                sentinel=c.rescale(c.add(-np.array(1<<62,dtype=object),-obs.c),37)+(len(exp[f])-1)
                audits.append(dict(layer=i,score_fits_natural=c.bound(st['score'])<=1<<62,c_fits=bool(obs.c.min()>=-(1<<62) and obs.c.max()<=(1<<62)+(1<<55)),delta_nonpositive=delta_nonpositive,row_sum_deviation=rowdev,row_tolerance=int(np.ceil(2*(1<<f)/(1<<14)))+len(ids),masked_sentinel_zero_index=bool(np.all(sentinel<=0)),causal_zero=bool(not np.any(st['probability'][:,np.triu_indices(len(ids),1)[0],np.triu_indices(len(ids),1)[1]]))))
                layers.append(entry);del st
            obs.layer=12
            if mode=='unrotated':
                z=c.layer_norm(x[-1:],oh['gamma'],oh['beta'],'final_ln',obs);fused=c.matmul(z,oh['embedding'].T)[0];tied=fused;aff=z
                np.testing.assert_array_equal(fused,baseline)
            else:
                z=zero_rms(x[-1:],label='final_ln',observe=obs);fused,tied,aff=integer_heads(z,hi)
            obs('final_tied_affine',aff,12)
            result=dict(layers=layers,ranges=obs.rows,audits=audits,fp32=summary(tied.astype(float)/2**24,fp),baseline=summary(tied.astype(float)/2**24,baseline.astype(float)/2**24),fused_fp32=summary(fused.astype(float)/2**24,fp),fused_baseline=summary(fused.astype(float)/2**24,baseline.astype(float)/2**24),fused_vs_tied=summary(tied.astype(float)/2**24,fused.astype(float)/2**24))
            results[mode]=result;np.save(dest/f'{mode}-logits.npy',tied);np.save(dest/f'{mode}-fused-logits.npy',fused);np.savez_compressed(dest/f'{mode}-channels.npz',stats=np.stack(obs.channels))
            if idx in [0,1,8,381,428]:np.save(dest/f'{mode}-final-hidden.npy',x)
            del obs,x;gc.collect()
        dump(dest/'summary.json',dict(case=case['name'],length=len(ids),split=case['split'],group=case['group'],token_sha=token_sha(ids),config_manifest_sha=sha(a.configs/'manifest.json'),modes=results,seconds=time.monotonic()-start))
        print('done',case['name'],len(ids),round(time.monotonic()-start,2),flush=True)
        del native,base_hidden,results;gc.collect()
    dump(a.out/f'worker-{a.shard}.json',dict(source_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),config_manifest_sha=sha(a.configs/'manifest.json'),cases_sha=sha(a.fixtures/'cases.json'),shard=a.shard,cases=len(indices),python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,transformers=transformers.__version__,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,threads=1))
if __name__=='__main__':main()
