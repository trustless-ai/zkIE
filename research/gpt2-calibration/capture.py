#!/usr/bin/env python3
"""Capture unmodified GPT-2 eager boundaries. Execute only under coord grant."""
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
import argparse, hashlib, json, platform, sys
from pathlib import Path

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--snapshot',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--repeats',type=int,default=1,choices=range(1,9)); args=ap.parse_args()
    assert args.snapshot.name=='607a30d783dfa663caf39e06633721c8d4cfcd7e'
    assert digest(args.snapshot/'model.safetensors')=='248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707'
    assert digest(args.snapshot/'config.json')=='0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4'
    args.output.mkdir(parents=True,exist_ok=False)
    for key in ['HF_HOME','XDG_CACHE_HOME','TORCH_HOME','MPLCONFIGDIR']: os.environ[key]=str(args.output/'cache'/key)
    import numpy as np, torch, transformers, safetensors
    import torch.nn.functional as F
    from transformers import GPT2Model, AutoTokenizer
    from transformers.models.gpt2 import modeling_gpt2
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    model=GPT2Model.from_pretrained(str(args.snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval()
    tok=AutoTokenizer.from_pretrained(str(args.snapshot),local_files_only=True,trust_remote_code=False)
    assert model.config._attn_implementation=='eager' and model.config.n_layer==12
    texts={'calibration':['The quick brown fox jumps over the lazy dog.','科学研究需要透明、可验证的数据和清晰的假设。','Una mañana tranquila en la ciudad, la gente camina hacia el trabajo.','Le calcul numérique exige de bien comprendre les erreurs d’arrondi.','اللغة العربية جميلة ومتنوعة، والعلوم تجمع الناس.','The number 123456789 is followed by symbols !@#$%^&*().','def fibonacci(n): return n if n < 2 else fibonacci(n-1)+fibonacci(n-2)','In a quiet forest, the river flows past the ancient trees.'], 'validation':['A different story begins on a cold winter evening.','数学と自然科学は世界を理解するための道具です。','Die Wissenschaft lebt von Experimenten und überprüfbaren Ergebnissen.','Привет мир, это независимый проверочный пример.','La precisione numerica dipende dai dati e dal calcolo.','SELECT count(*) FROM measurements WHERE value > 0;','🙂🌍🚀 multilingual emoji test with punctuation and numbers 2026.','A wholly separate validation sentence about models and evidence.']}
    cases=[]
    for split,items in texts.items():
        for j,s in enumerate(items):
            ids=tok.encode(s,add_special_tokens=False); cases.append((split,f'text_{j}',ids,s))
        rng=np.random.default_rng(17001 if split=='calibration' else 29009)
        for j in range(args.repeats):
            for n in [1,2,8,16,32,64,128,256]: cases.append((split,f'random_{j}_{n}',rng.integers(0,50257,size=n,dtype=np.int32).tolist(),None))
        for j,(n,val) in enumerate([(2,0),(32,50256),(128,42)]): cases.append((split,f'edge_{j}',[val]*n,None))
    # Reject identical whole sequences; repeated individual tokens are expected.
    c={tuple(x[2]) for x in cases if x[0]=='calibration'}; v={tuple(x[2]) for x in cases if x[0]=='validation'}
    # Distinct boundary cases for each split, preserving deterministic stress coverage.
    cases=[(sp,name,([((i+1)%50257) for i in ids] if sp=='validation' and name.startswith('edge_') else ids),txt) for sp,name,ids,txt in cases]
    assert not ({tuple(x[2]) for x in cases if x[0]=='calibration'} & {tuple(x[2]) for x in cases if x[0]=='validation'})
    arrays={}; hooks=[]; current={'layer':None}; actual_softmax=F.softmax
    def save(name,t):
        if torch.is_tensor(t): arrays[name]=t.detach().cpu().numpy().copy()
    def bind(module,name):
        def hook(mod,inp,out):
            if inp and torch.is_tensor(inp[0]): save(name+'.input',inp[0])
            first=out[0] if isinstance(out,tuple) else out
            save(name+'.output',first)
            if name.endswith('.attn.c_attn'):
                q,k,v=first.split(768,dim=-1)
                for key,tensor in [('q',q),('k',k),('v',v)]: save(name+'.'+key,tensor)
        hooks.append(module.register_forward_hook(hook))
    bind(model.wte,'embedding.token'); bind(model.wpe,'embedding.position'); bind(model.drop,'embedding.sum_dropout')
    for i in range(2):
        block=model.h[i]; p=f'layer{i}'
        for name,mod in [('block',block),('ln1',block.ln_1),('attn',block.attn),('attn.c_attn',block.attn.c_attn),('attn.c_proj',block.attn.c_proj),('ln2',block.ln_2),('mlp',block.mlp),('mlp.c_fc',block.mlp.c_fc),('mlp.act',block.mlp.act),('mlp.c_proj',block.mlp.c_proj)]: bind(mod,p+'.'+name)
    count=0
    def softmax(x,*a,**kw):
        nonlocal count
        y=actual_softmax(x,*a,**kw)
        if sys._getframe(1).f_code is modeling_gpt2.eager_attention_forward.__code__:
            if count<2: save(f'layer{count}.softmax.input',x); save(f'layer{count}.softmax.output',y)
            count+=1
        return y
    F.softmax=softmax; index=[]
    try:
        with torch.inference_mode():
            for split,name,ids,txt in cases:
                arrays={}; count=0
                result=model(input_ids=torch.tensor([ids],dtype=torch.long),use_cache=False)
                assert count==12 and len(arrays)>=40, (count,len(arrays))
                d=args.output/split; d.mkdir(exist_ok=True); path=d/(name+'.npz'); np.savez(path,**arrays)
                index.append({'split':split,'name':name,'tokens':ids,'text':txt,'length':len(ids),'path':str(path.relative_to(args.output)),'sha256':digest(path),'arrays':{k:list(v.shape) for k,v in arrays.items()}})
                print(split,name,len(ids),len(arrays),flush=True)
    finally:
        F.softmax=actual_softmax
        for h in hooks: h.remove()
    manifest={'dataset_seeds':{'calibration':17001,'validation':29009},'revision':args.snapshot.name,'weights_sha256':digest(args.snapshot/'model.safetensors'),'config_sha256':digest(args.snapshot/'config.json'),'tokenizer_sha256':digest(args.snapshot/'tokenizer.json'),'python':sys.version,'torch':torch.__version__,'transformers':transformers.__version__,'numpy':np.__version__,'safetensors':safetensors.__version__,'platform':platform.platform(),'device':'cpu','dtype':'float32','attention':'eager','threads':4,'cases':index,'provenance':'same forward hooks and original eager softmax arguments/results; q/k/v are lossless views of c_attn output'}
    (args.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__': main()
