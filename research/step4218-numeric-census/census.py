#!/usr/bin/env python3
"""Full-checkpoint numeric orchestration. No production imports or proof calls."""
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import argparse
import hashlib
import importlib.util
import json
import math
import platform
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research'))
from common.numeric import add, bound, compact, layer_norm, matmul, mul, rescale, softmax

WEIGHTS_SHA = '248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707'
WIDTHS = [16,19,20,21,22,23,24]
CENTER = ((1 << 64)-(1 << 32))//2


from common.gpt2 import sha


from common.gpt2 import bits


def errors(x):
    x=np.asarray(x,dtype=np.float64).ravel(); a=np.abs(x)
    return dict(mae=float(a.mean()),signed_mean=float(x.mean()),max=float(a.max()),
                p99=float(np.quantile(a,.99)),p999=float(np.quantile(a,.999)),
                rmse=float(np.sqrt(np.mean(x*x))))


from common.gpt2 import quantize as _quantize

def quantize(x,f=12):
    """Historical keyword-compatible entry into the checked shared encoder."""
    return _quantize(x,f)


class Observer:
    def __init__(self,case,out):
        self.case=case;self.out=out;self.layer=-1;self.rows=[];self.error_rows=[]
        self.stage_hashes={};self.contracts=[]
    def __call__(self,name,x,f):
        x=np.asarray(x);lo,hi=int(x.min()),int(x.max());v=np.abs(x.astype(np.float64)).ravel()
        row=dict(case=self.case,layer=self.layer,stage=name,shape=list(x.shape),fraction_bits=f,
                 elements=x.size,min=lo,max=hi,abs_p99=float(np.quantile(v,.99)),
                 abs_p999=float(np.quantile(v,.999)),abs_p9999=float(np.quantile(v,.9999)),
                 signed_bits=bits(lo,hi),suggested_sample_bits=bits(lo,hi)+2,
                 exceeds_i64=lo<-(1<<63) or hi>=(1<<63),
                 exceeds_goldilocks_center=lo<-CENTER or hi>CENTER,
                 outside_width={str(b):int(np.count_nonzero((x<-(1<<(b-1)))|(x>=(1<<(b-1))))) for b in WIDTHS})
        self.rows.append(row)
        if x.dtype != object:
            self.stage_hashes[str(self.layer)+'.'+name]=hashlib.sha256(np.ascontiguousarray(x,dtype='<i8').tobytes()).hexdigest()
        else:
            self.stage_hashes[str(self.layer)+'.'+name]=hashlib.sha256(','.join(map(str,x.ravel())).encode()).hexdigest()
        return x
    def compare(self,name,x,f,fp):
        self.error_rows.append(dict(case=self.case,layer=self.layer,stage=name,
                                    **errors(np.asarray(x,dtype=np.float64)/(1<<f)-np.asarray(fp,dtype=np.float64))))
    def contract(self,name,x,width):
        n=int(np.count_nonzero((x<-(1<<(width-1)))|(x>=(1<<(width-1)))))
        self.contracts.append(dict(case=self.case,layer=self.layer,stage=name,width=width,
                                   violations=n,elements=x.size))
    def save(self):
        data=dict(ranges=self.rows,errors=self.error_rows,contracts=self.contracts,stage_hashes=self.stage_hashes)
        (self.out/'census.json').write_text(json.dumps(data,indent=2)+'\n')


from common.gpt2 import parameters


def block(x,p,exp,gt,obs,fp=None):
    length=len(x);saved={}
    def stage(name,value,f,ref=None):
        saved[name]=obs(name,compact(value),f)
        if fp is not None and ref is not None:obs.compare(name,value,f,fp[ref].reshape(value.shape))
        return saved[name]
    obs.contract('ln1.input',x,16);stage('input',x,12,'ln1.input')
    l1=stage('ln1',layer_norm(x,p['g1'],p['b1'],'ln1',obs),12,'ln1.output')
    qkv=stage('qkv',add(matmul(l1,p['wq']),mul(p['bq'],4096)),24,'qkv.output')
    q,k,v=[qkv[:,j*768:(j+1)*768].reshape(length,12,64).transpose(1,0,2) for j in range(3)]
    for name,t,w in [('q',q,29),('k',k,29),('v',v,28)]:stage(name,t,24);obs.contract(name,t,w)
    score=stage('score',matmul(q,k.transpose(0,2,1)),51)
    if fp is not None:
        valid=np.tril_indices(length)
        obs.compare('score.active',score[:,valid[0],valid[1]],51,fp['score'][0,:,valid[0],valid[1]].T)
    prob=stage('probability',softmax(score,exp,obs),15,'probability')
    assert np.all(prob[:,np.triu_indices(length,1)[0],np.triu_indices(length,1)[1]]==0)
    context=stage('context',matmul(prob,v),39)
    concat=context.transpose(1,0,2).reshape(length,768)
    if fp is not None:obs.compare('context',concat,39,fp['attn_proj.input'].reshape(length,768))
    op=stage('attention_projection',add(matmul(concat,p['wo']),p['bo']),51,'attn_proj.output')
    residual=stage('residual',add(mul(x,1<<39),op),51,'ln2.input')
    shared=stage('shared',rescale(residual,39),12,'ln2.input');obs.contract('ln2.input',shared,19)
    l2=stage('ln2',layer_norm(shared,p['g2'],p['b2'],'ln2',obs),12,'ln2.output')
    fc=stage('fc',add(matmul(l2,p['wf']),mul(p['bf'],4096)),24,'fc.output')
    grid=stage('gelu.grid',rescale(fc,12),12)
    gelu=stage('gelu',add(mul(np.maximum(grid,0),4),gt[np.asarray(np.minimum(np.abs(grid),5*4096),dtype=np.int64)]),14,'gelu.output')
    projection=stage('projection',add(matmul(gelu,p['wp']),mul(p['bp'],16384)),26,'mlp_proj.output')
    m=stage('mlp',rescale(projection,14),12,'mlp_proj.output')
    out=stage('output',add(shared,m),12,'block.output')
    return out,saved


from common.gpt2 import capture


def cases(tokenizer,baseline):
    texts={
        'prose':'The river crossed the quiet town. People discussed science, music, history and the changing weather. A careful observer wrote down what happened each day. ',
        'code':'def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)\n# Validate the result and print each integer.\n',
        'multilingual':'科学研究需要可复核的数据。 La precisión numérica importa. 日本語の文章を読みます。 العربية لغة جميلة. ',
        'numbers':'Measurements: -0.0001, 123456789, 3.1415926535, 1e-12; timestamp 2026-12-30; table rows contain counts, units and percentages. '}
    result=[]
    for name,n,bucket in [('prose',13,16),('code',16,16),('multilingual',60,64),('numbers',64,64),
                          ('prose',500,512),('code',512,512),('multilingual',997,1024),('numbers',1024,1024)]:
        ids=tokenizer.encode(texts[name]*max(2,n//10),add_special_tokens=False)[:n]
        assert len(ids)==n
        result.append((name+'-'+str(n),ids,bucket))
    result.append(('prior-random-500',json.loads(baseline.read_text())['tokens'],512))
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--snapshot',type=Path,required=True)
    ap.add_argument('--exp-table',type=Path,required=True);ap.add_argument('--gelu-table',type=Path,required=True)
    ap.add_argument('--baseline-manifest',type=Path,required=True);ap.add_argument('--baseline-reference',type=Path,required=True)
    ap.add_argument('--baseline-input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--only',default='');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    assert sha(args.snapshot/'model.safetensors')==WEIGHTS_SHA
    import torch,transformers
    from transformers import GPT2Model,AutoTokenizer
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    model=GPT2Model.from_pretrained(str(args.snapshot),local_files_only=True,trust_remote_code=False,
        use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval()
    assert model.config.n_layer==12 and model.config.n_embd==768 and model.config.activation_function=='gelu_new'
    state=model.state_dict();params=[parameters(state,i) for i in range(12)]
    wte=quantize(state['wte.weight'].numpy());wpe=quantize(state['wpe.weight'].numpy())
    gf=quantize(state['ln_f.weight'].numpy());bf=quantize(state['ln_f.bias'].numpy())
    exp=np.fromfile(args.exp_table,dtype='<i8');gt=np.fromfile(args.gelu_table,dtype='<i8')
    assert len(exp)==196609 and len(gt)==20481
    tok=AutoTokenizer.from_pretrained(str(args.snapshot),local_files_only=True,trust_remote_code=False)
    index=[]
    for name,ids,bucket in cases(tok,args.baseline_manifest):
        if args.only and name not in args.only.split(','):continue
        out=args.out/name;out.mkdir(exist_ok=True)
        if (out/'summary.json').exists():
            index.append(json.loads((out/'summary.json').read_text()));print('reused',name,flush=True);continue
        start=time.monotonic();obs=Observer(name,out)
        native,fp_hidden,fp_logits=capture(model,ids)
        # Shared WTE Q12 is quantized once. WPE Q12 independently; exact integer add.
        x=add(wte[ids],wpe[:len(ids)])
        embedding_native=native[0]['block.input'].reshape(len(ids),768)
        old_input=quantize(embedding_native)
        obs('embedding.wte',wte[ids],12);obs('embedding.wpe',wpe[:len(ids)],12);obs('embedding.sum',x,12)
        obs.compare('embedding.sum',x,12,embedding_native)
        embedding=dict(changed_vs_quantize_after_fp32_add=int(np.count_nonzero(x!=old_input)),
                       max_integer_difference=int(np.max(np.abs(x-old_input))),
                       shared_weight_sha256=hashlib.sha256(wte.astype('<i8').tobytes()).hexdigest())
        # Existing user entry point has only Block0. Check its archived full trace
        # on exactly its old quantize-after-add input, before full-model extension.
        baseline_check=None
        if name=='prior-random-500':
            bx=np.fromfile(args.baseline_input,dtype='<i8').reshape(512,768)[:500]
            assert np.array_equal(bx,old_input)
            dummy=Observer('baseline-check',out)
            _,bs=block(bx,params[0],exp,gt,dummy)
            mapping={'ln1':'ln1','qkv':'qkv','score':'score','probability':'probability','context':'context',
                     'residual':'residual','shared':'shared-q12','ln2':'ln2-q12','fc':'fc-q24',
                     'gelu':'gelu-q14','projection':'projection-q26','mlp':'mlp-q12','output':'output-q12'}
            baseline_check={}
            for key,file in mapping.items():
                path=args.baseline_reference/(file+'.i64le')
                if not path.exists():path=args.baseline_reference/(key+'.i64le')
                v=bs[key];shape=list(v.shape)
                if key in ['score','probability']:shape=[12,512,512]
                elif key=='context':shape=[12,512,64]
                else:shape[0]=512
                expected=np.fromfile(path,dtype='<i8').reshape(shape)
                if key in ['score','probability']:actual=expected[:,:500,:500]
                elif key=='context':actual=expected[:,:500]
                else:actual=expected[:500]
                count=int(np.count_nonzero(v!=actual));baseline_check[key]=count
                assert count==0,(key,count)
            del bs
        for i,p in enumerate(params):
            obs.layer=i;x,stages=block(x,p,exp,gt,obs,native[i])
            # Persist compact per-layer hidden states and final logits internally;
            # large scores/witnesses are hashed/statistically summarized only.
            assert x.dtype != object
            np.save(out/('hidden-'+str(i)+'.npy'),x)
            print(name,'layer',i,'bits',bits(int(x.min()),int(x.max())),
                  'elapsed',round(time.monotonic()-start,2),flush=True)
            del stages;native[i].clear()
        obs.layer=12;obs.contract('final_ln.input',x,16)
        final=obs('final_ln.output',layer_norm(x,gf,bf,'final_ln',obs),12)
        obs.compare('final_ln.output',final,12,fp_hidden)
        logits=obs('lm_head.last_logits',matmul(final[-1:],wte.T)[0],24)
        obs.compare('lm_head.last_logits',logits,24,fp_logits)
        # LM head adds no bias; same quantized WTE object is reused, no second quantization.
        iq=np.argsort(-logits,kind='stable');fq=np.argsort(-fp_logits,kind='stable')
        for file,array in [('tokens',np.array(ids)),('logits-q24',logits),('logits-fp32',fp_logits)]:np.save(out/(file+'.npy'),array)
        result=dict(case=name,length=len(ids),numeric_bucket=bucket,padding=bucket-len(ids),
                    padding_semantics='implicit zero rows, active causal inference; no production bucket change',
                    embedding=embedding,baseline_check=baseline_check,top1_integer=int(iq[0]),top1_fp32=int(fq[0]),
                    top1_agrees=bool(iq[0]==fq[0]),topk_overlap={str(k):len(set(iq[:k])&set(fq[:k]))/k for k in [5,10,50]},
                    logits_error=errors(logits.astype(float)/(1<<24)-fp_logits),
                    seconds=time.monotonic()-start,files={p.name:sha(p) for p in out.glob('*.npy')})
        obs.save();(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');index.append(result)
        del native
    manifest=dict(checkpoint=args.snapshot.name,weight_sha256=WEIGHTS_SHA,
                  table_hashes={'exp':sha(args.exp_table),'gelu':sha(args.gelu_table)},
                  python=sys.version,torch=torch.__version__,numpy=np.__version__,transformers=transformers.__version__,
                  compute_threads=1,case_summaries=index,source_files={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'research/common/numeric.py']})
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('complete',len(index),flush=True)

if __name__=='__main__':main()
