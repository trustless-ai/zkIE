from shared import *
import argparse,time,subprocess,resource,platform

class Observe:
    def __init__(self):self.rows=[];self.layer=0;self.channels=[];self.c=None
    def __call__(self,n,x,f):
        r=range_row(n,x,f);r['layer']=self.layer;self.rows.append(r)
        if n=='qkv':self.channels.append(channel_stats(x))
        if n=='softmax.c':self.c=x.copy()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--snapshot',type=Path,required=True);ap.add_argument('--fixtures',type=Path,required=True);ap.add_argument('--tables',type=Path,required=True);ap.add_argument('--configs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=1);ap.add_argument('--only',default='');a=ap.parse_args()
    state,exp,gt=setup(a.snapshot,a.tables)
    import torch,transformers
    from transformers import GPT2Model
    model=GPT2Model.from_pretrained(str(a.snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval()
    configs={m:json.loads((a.configs/(m+'.json')).read_text()) for m in MODES if m!='baseline'}
    params={m:[transformed(state,i,m,configs[m]['layers'][i] if m!='baseline' else identity())[0] for i in range(12)] for m in MODES}
    wte=c.quantize(state['wte.weight'].numpy());wpe=c.quantize(state['wpe.weight'].numpy());gf=c.quantize(state['ln_f.weight'].numpy());bf=c.quantize(state['ln_f.bias'].numpy())
    cases=json.loads((a.fixtures/'cases.json').read_text());a.out.mkdir(parents=True,exist_ok=True)
    config_hashes={m:sha(a.configs/(m+'.json')) for m in configs};assert all(v['cases_sha']==sha(a.fixtures/'cases.json') for v in configs.values())
    for idx,case in enumerate(cases):
        if idx%a.shards!=a.shard or (a.only and case['name'] not in a.only.split(',')):continue
        dest=a.out/case['name'];dest.mkdir(exist_ok=True);assert not (dest/'summary.json').exists(),'refuse overwrite'
        start=time.monotonic();ids=case['tokens'];x0=c.add(wte[ids],wpe[:len(ids)]);result={};base_hidden=[];baseline=None
        if case['split']=='new_holdout':
            with torch.inference_mode():fp=(model(input_ids=torch.tensor([ids]),use_cache=False).last_hidden_state[0,-1]@model.wte.weight.T).numpy()
        else:fp=np.load(Path(case['archive'])/'logits-fp32.npy').reshape(-1)
        np.save(dest/'fp32.npy',fp)
        for mode in MODES:
            x=x0.copy();obs=Observe();diffs=[];exact=[]
            for layer in range(12):
                obs.layer=layer;f=12 if layer==11 else 15
                x,st=block(x,params[mode][layer],exp[f],gt,obs,prob_bits=f)
                if mode=='baseline':base_hidden.append(x.copy())
                else:diffs.append(dict(layer=layer,changed=int(np.count_nonzero(x!=base_hidden[layer])),max_delta=c.bound(c.add(x,-base_hidden[layer]))))
                # Exact K translation tested at all layers on representative cases.
                if mode in ['center','remove_bias'] and idx in [0,1,8,381,428]:
                    cfg=configs[mode]['layers'][layer]
                    shift=np.asarray(cfg['center_q24'] if mode=='center' else c.mul(c.parameters(state,layer)['bq'][768:1536],4096)).reshape(12,64)
                    rowshift=c.matmul(st['q'],shift[:,:,None])[:,:,0]
                    oldscore=c.add(st['score'],rowshift[:,:,None]);oldc=[]
                    pp=c.softmax(oldscore,exp[f],lambda n,t,b:oldc.append(t.copy()) if n=='softmax.c' else None)
                    assert np.array_equal(pp,st['probability'])
                    assert np.array_equal(c.add(obs.c,rowshift),oldc[0])
                    # Valid deltas, nearest grids and clipped lookup indexes agree.
                    for h in range(12):
                        valid=np.tril_indices(len(ids));d1=c.add(st['score'][h],-obs.c[h,:,None])[valid];d2=c.add(oldscore[h],-oldc[0][h,:,None])[valid]
                        assert np.array_equal(d1,d2)
                    exact.append(dict(layer=layer,probability_c_delta_exact=True,valid_elements=12*len(ids)*(len(ids)+1)//2))
                del st
            obs.layer=12;last=c.layer_norm(x[-1:],gf,bf,'final_ln',obs);logits=c.matmul(last,wte.T)[0]
            if mode=='baseline':
                baseline=logits.copy()
                if case['split']!='new_holdout':
                    old=Path('/data/zkie/zkie-step42202-evidence/final-cases')/case['name'];assert np.array_equal(logits,np.load(old/'logits-q12.npy'));assert np.array_equal(x,np.load(old/'block11-q12.npy'))
            if mode in ['center','remove_bias']:assert np.array_equal(logits,baseline) and all(v['changed']==0 for v in diffs)
            np.save(dest/(mode+'-logits.npy'),logits);np.savez_compressed(dest/(mode+'-channels.npz'),stats=np.stack(obs.channels))
            result[mode]=dict(fp32=metrics.summary(logits.astype(float)/2**24,fp),baseline=metrics.summary(logits.astype(float)/2**24,baseline.astype(float)/2**24),hidden_differences=diffs,ranges=obs.rows,translation_checks=exact)
        dump(dest/'summary.json',dict(case=case['name'],split=case['split'],group=case['group'],length=len(ids),first_id=ids[0],token_sha=hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest(),configs=config_hashes,modes=result,seconds=time.monotonic()-start))
        print('done',case['name'],len(ids),round(time.monotonic()-start,2),flush=True)
    dump(a.out/f'worker-{a.shard}.json',dict(source_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),configs=config_hashes,cases_sha=sha(a.fixtures/'cases.json'),python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,transformers=transformers.__version__,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,shard=a.shard,shards=a.shards))
if __name__=='__main__':main()
