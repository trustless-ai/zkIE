"""Evaluate frozen configs on all477 cases; never modify calibration artifacts."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import sys,json,time,argparse,subprocess,resource,gc,platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common import numeric as c
from common.rotated import zero_rms,integer_heads
from common.orthogonal import rotate
from common.block import block
from common.dataset import load_cases,dump,token_sha
from common.metrics import summary,errors
from common.ranges import range_row
from common.precision import derived,TARGETS
from common.gpt2 import sha,WEIGHTS_SHA,capture

from common.observation import DetailedObserver as Observer

def main():
    ap=argparse.ArgumentParser()
    for k in ['snapshot','fixtures','tables','configs','previous','out']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--shard',type=int,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    import torch,transformers
    from transformers import GPT2Model
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert sha(a.snapshot/'model.safetensors')==WEIGHTS_SHA
    manifest=json.loads((a.configs/'manifest.json').read_text());mh=sha(a.configs/'manifest.json')
    assert sha(a.fixtures/'cases.json')==manifest['cases_sha']
    for n,h in manifest['files'].items():assert sha(a.configs/n)==h,n
    ps={}
    for mode in ('r1','r1r2','r1r2r3'):
        ps[mode]=[]
        for i in range(12):
            p=dict(np.load(a.configs/f'{mode}-{i}.npz'));p.update(g1=None,b1=None,g2=None,b2=None);ps[mode].append(p)
    head=dict(np.load(a.configs/'head.npz'))
    exp={f:np.fromfile(a.tables/f'exp-q14-q{f}.i64le',dtype='<i8') for f in (12,15)}
    gt=np.fromfile('/data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le',dtype='<i8')
    model=GPT2Model.from_pretrained(str(a.snapshot),local_files_only=True,use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval()
    cases=load_cases(a.fixtures/'cases.json');indices=json.loads((a.configs/'shards.json').read_text())[a.shard]
    for idx in indices:
        case=cases[idx];ids=case['tokens'];dest=a.out/case['name'];dest.mkdir(exist_ok=True)
        assert not (dest/'summary.json').exists(),'completed case must not be overwritten'
        start=time.monotonic();native,_,fp=capture(model,ids);prior=a.previous/case['name']
        if (prior/'fp32.npy').exists():np.testing.assert_array_equal(fp,np.load(prior/'fp32.npy'))
        np.save(dest/'fp32.npy',fp)
        results={}
        for mode,params in ps.items():
            obs=Observer();x=c.add(head['embedding'][ids],head['position'][:len(ids)]);layers=[];audits=[]
            for i,p in enumerate(params):
                obs.layer=i;pb=12 if i==11 else 15;d=derived(p['qkv_fraction_bits'],pb)
                x,st=block(x,p,exp[pb],gt,obs,pb,zero_rms)
                pp=st['probability'].astype(float)/(1<<pb);rp=native[i]['probability'][0];valid=np.tril_indices(len(ids))
                entry=dict(layer=i,fp32=errors(x.astype(float)/4096-rotate(native[i]['block.output'][0].astype(float))),attention_probability=errors((pp-rp)[:,valid[0],valid[1]]),attention_max_row_tv=float(.5*np.max(np.abs(pp-rp).sum(-1))))
                for label in ('ln1','ln2'):
                    ref=native[i][label+'.input'][0].astype(float);norm=(ref-ref.mean(-1,keepdims=True))/np.sqrt(ref.var(-1,keepdims=True)+1e-5)
                    entry[label+'_output']=errors(st[label].astype(float)/4096-rotate(norm))
                sentinel=c.rescale(c.add(-np.array(1<<62,dtype=object),-obs.c),d['softmax_shift'])+12*16384
                audits.append(dict(layer=i,score_fraction_bits=d['score'],score_fits_natural=c.bound(st['score'])<=1<<62,c_fits=bool(obs.c.min()>=-(1<<62) and obs.c.max()<=(1<<62)+(16<<d['score'])),delta_nonpositive=all(r['max']<=0 for r in obs.rows if r['layer']==i and r['stage'].startswith('softmax.delta')),row_sum_deviation=int(np.max(np.abs(st['probability'].sum(-1)-(1<<pb)))),row_tolerance=int(np.ceil(2*(1<<pb)/(1<<14)))+len(ids),masked_sentinel_zero_index=bool(np.all(sentinel<=0)),causal_zero=bool(not np.any(st['probability'][:,np.triu_indices(len(ids),1)[0],np.triu_indices(len(ids),1)[1]]))))
                layers.append(entry);del st
            obs.layer=12;z=zero_rms(x[-1:],label='final_ln',observe=obs);fused,tied,aff=integer_heads(z,head);obs('final_tied_affine',aff,12)
            fixed=np.load(prior/f'{mode}-logits.npy') if (prior/f'{mode}-logits.npy').exists() else None
            results[mode]=dict(layers=layers,ranges=obs.rows,audits=audits,fp32=summary(tied.astype(float)/2**24,fp),fixed=summary(tied.astype(float)/2**24,fixed.astype(float)/2**24) if fixed is not None else None,fixed_integer_different=int(np.count_nonzero(tied!=fixed)) if fixed is not None else None)
            np.save(dest/f'{mode}-logits.npy',tied);dump(dest/f'{mode}-channels.json',obs.channels);dump(dest/f'{mode}-violations.json',obs.violations)
            if idx in (0,1,8,381,428):np.save(dest/f'{mode}-final-hidden.npy',x)
            del x,obs;gc.collect()
        dump(dest/'summary.json',dict(case=case['name'],length=len(ids),split=case['split'],cohort=case.get('cohort','historical'),group=case['group'],token_sha=token_sha(ids),config_manifest_sha=mh,modes=results,seconds=time.monotonic()-start))
        print('done',case['name'],len(ids),round(time.monotonic()-start,2),flush=True);del native,results;gc.collect()
    dump(a.out/f'worker-{a.shard}.json',dict(source_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),config_manifest_sha=mh,cases_sha=sha(a.fixtures/'cases.json'),cases=len(indices),shard=a.shard,threads=1,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,transformers=transformers.__version__))
if __name__=='__main__':main()
