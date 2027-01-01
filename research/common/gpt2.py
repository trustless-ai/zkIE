"""Pinned GPT-2 research fixture/parameter utilities; no production imports."""
import hashlib,sys
from pathlib import Path
import numpy as np
from common.numeric import *
WEIGHTS_SHA="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
CENTER=((1<<64)-(1<<32))//2
from common.rotated import quantize
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def bits(lo,hi):
    return max(1, (-int(lo)-1).bit_length()+1 if lo<0 else 1,
               int(hi).bit_length()+1 if hi>=0 else 1)


def parameters(state,i):
    p=f'h.{i}.'
    def q(key,f=12):return quantize(state[p+key].numpy(),f)
    return dict(g1=q('ln_1.weight'),b1=q('ln_1.bias'),g2=q('ln_2.weight'),b2=q('ln_2.bias'),
                wq=q('attn.c_attn.weight'),bq=q('attn.c_attn.bias'),
                wo=q('attn.c_proj.weight'),bo=q('attn.c_proj.bias',51),
                wf=q('mlp.c_fc.weight'),bf=q('mlp.c_fc.bias'),wp=q('mlp.c_proj.weight'),bp=q('mlp.c_proj.bias'))


def capture(model,ids):
    import torch
    import torch.nn.functional as F
    from transformers.models.gpt2 import modeling_gpt2
    arrays=[{} for _ in range(12)];handles=[];counter=0
    def bind(module,layer,name):
        def hook(_,inp,out):
            arrays[layer][name+'.input']=inp[0].detach().numpy().copy()
            arrays[layer][name+'.output']=(out[0] if isinstance(out,tuple) else out).detach().numpy().copy()
        handles.append(module.register_forward_hook(hook))
    for i,b in enumerate(model.h):
        for name,m in [('ln1',b.ln_1),('qkv',b.attn.c_attn),('attn_proj',b.attn.c_proj),
                       ('ln2',b.ln_2),('fc',b.mlp.c_fc),('gelu',b.mlp.act),('mlp_proj',b.mlp.c_proj),('block',b)]:bind(m,i,name)
    original=F.softmax
    def wrapped(x,*a,**kw):
        nonlocal counter
        y=original(x,*a,**kw)
        if sys._getframe(1).f_code is modeling_gpt2.eager_attention_forward.__code__:
            arrays[counter]['score']=x.detach().numpy().copy()
            arrays[counter]['probability']=y.detach().numpy().copy();counter+=1
        return y
    F.softmax=wrapped
    try:
        with torch.inference_mode():out=model(input_ids=torch.tensor([ids]),use_cache=False).last_hidden_state
        assert counter==12
        with torch.inference_mode():logits=(out[0,-1]@model.wte.weight.T).numpy().copy()
        return arrays,out.detach().numpy()[0].copy(),logits
    finally:
        F.softmax=original
        for h in handles:h.remove()


