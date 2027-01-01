#!/usr/bin/env python3
"""Original-model FP32 plus reused wide integer Block, sharded independent cases."""
from shared import *
import argparse,time,platform

class Observer:
    def __init__(self):self.rows=[];self.layer=0;self.contracts=[]
    def __call__(self,name,x,f):
        x=np.asarray(x);lo=int(x.min());hi=int(x.max())
        self.rows.append(dict(layer=self.layer,stage=name,fraction_bits=f,min=lo,max=hi,signed_bits=c.bits(lo,hi),
            beyond_i64=lo<-(1<<63) or hi>=(1<<63),beyond_center=lo<-c.CENTER or hi>c.CENTER))
        return x
    def contract(self,name,x,width):
        self.contracts.append(dict(layer=self.layer,stage=name,width=width,violations=int(np.count_nonzero((x<-(1<<(width-1)))|(x>=(1<<(width-1)))))))

def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--cases',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--exp-table',type=Path,required=True);p.add_argument('--gelu-table',type=Path,required=True)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--only',default='');a=p.parse_args()
    assert sha(a.snapshot/'model.safetensors')==c.WEIGHTS_SHA
    import torch,transformers
    from transformers import GPT2Model
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    model=GPT2Model.from_pretrained(str(a.snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval()
    state=model.state_dict();params=[c.parameters(state,i) for i in range(12)]
    wte=c.quantize(state['wte.weight'].numpy());wpe=c.quantize(state['wpe.weight'].numpy())
    gf=c.quantize(state['ln_f.weight'].numpy());bf=c.quantize(state['ln_f.bias'].numpy())
    exp=np.fromfile(a.exp_table,dtype='<i8');gt=np.fromfile(a.gelu_table,dtype='<i8')
    assert len(exp)==196609 and len(gt)==20481
    cases=json.loads(a.cases.read_text());a.out.mkdir(parents=True,exist_ok=True)
    for index,case in enumerate(cases):
        if index%a.shards!=a.shard or (a.only and case['name'] not in a.only.split(',')):continue
        out=a.out/case['name'];out.mkdir(exist_ok=True)
        if (out/'summary.json').exists():
            saved=json.loads((out/'summary.json').read_text());assert saved['tokens_sha256']==hashlib.sha256(np.array(case['tokens'],dtype='<i8').tobytes()).hexdigest()
            print('reuse completed',case['name'],flush=True);continue
        start=time.monotonic();ids=case['tokens'];native,_,fp_logits=c.capture(model,ids)
        x=c.add(wte[ids],wpe[:len(ids)]);obs=Observer();ih=[];fh=[];inc_i=[];inc_f=[];contrib={}
        for layer in range(12):
            obs.layer=layer;x,st=c.block(x,params[layer],exp,gt,obs)
            f=native[layer];ih.append(x.copy());fh.append(f['block.output'][0].copy())
            ikeys=['input','attention_projection','residual','shared','projection','mlp','output']
            fkeys=['block.input','attn_proj.output','ln2.input','ln2.input','mlp_proj.output','mlp_proj.output','block.output']
            inc_i.append(np.stack([st[k][:,CHANNELS] for k in ikeys],axis=0))
            inc_f.append(np.stack([f[k][0][:,CHANNELS] for k in fkeys],axis=0))
            if layer==2:
                fa=f['gelu.output'][0,0];fw=state['h.2.mlp.c_proj.weight'].numpy()[:,447];fb=float(state['h.2.mlp.c_proj.bias'][447]);ft=float(f['mlp_proj.output'][0,0,447])
                ia=st['gelu'][0];iw=params[2]['wp'][:,447];ib=int(params[2]['bp'][447])*16384;it=int(st['projection'][0,447])
                contrib=dict(fp32=contribution(fa,fw,fb,ft),integer=contribution(ia,iw,ib,it,True),
                    fp32_activation_max=float(np.abs(fa).max()),fp32_weight_abs_quantiles=np.quantile(np.abs(fw),[.5,.9,.99,1]).tolist(),
                    q26_target=it,q12_increment=int(st['mlp'][0,447]),q26_bias=ib,fp32_bias=fb,
                    q26_to_q12='half-offset Floor, ties toward +infinity; static weight/bias RNE Q12')
                np.savez(out/'layer2-contributions.npz',fp_activation=fa,fp_weight=fw,fp_product=fa.astype(np.float64)*fw.astype(np.float64),fp_bias=fb,
                    integer_activation=ia,integer_weight=iw,integer_product=c.mul(ia,iw),integer_bias=ib)
            native[layer].clear();del st
        last=c.layer_norm(x[-1:],gf,bf);logits=c.matmul(last,wte.T)[0]
        np.save(out/'hidden-fp32.npy',np.stack(fh));np.save(out/'hidden-q12.npy',np.stack(ih))
        np.savez(out/'increments.npz',fp32=np.stack(inc_f),integer=np.stack(inc_i),channels=CHANNELS,
            stages=['input','attention_projection','residual','shared','projection','mlp','output'],fraction_bits=[12,51,51,12,26,12,12])
        np.save(out/'logits-fp32.npy',fp_logits);np.save(out/'logits-q24.npy',logits)
        dump(out/'summary.json',dict(name=case['name'],group=case['group'],kind=case['kind'],length=len(ids),first_id=ids[0],
            tokens_sha256=hashlib.sha256(np.array(ids,dtype='<i8').tobytes()).hexdigest(),seconds=time.monotonic()-start,
            logits=metrics.summary(logits.astype(float)/2**24,fp_logits),contribution=contrib,ranges=obs.rows,contracts=obs.contracts))
        print('done',case['name'],'L',len(ids),'sec',round(time.monotonic()-start,3),flush=True)
    dump(a.out/f'worker-{a.shard}.json',dict(shard=a.shard,shards=a.shards,python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,transformers=transformers.__version__,
        weights_sha256=c.WEIGHTS_SHA,cases_sha256=sha(a.cases),exp_sha256=sha(a.exp_table),gelu_sha256=sha(a.gelu_table),
        sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(__file__).with_name('shared.py'),ROOT/'research/common/numeric.py',ROOT/'research/step4218-numeric-census/census.py']},threads=1))
if __name__=='__main__':main()
