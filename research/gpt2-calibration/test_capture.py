#!/usr/bin/env python3
"""Check that observing module boundaries and softmax preserves full model output."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
import sys,torch
import torch.nn.functional as F
from transformers import GPT2Model
from transformers.models.gpt2 import modeling_gpt2
torch.set_num_threads(2); torch.set_num_interop_threads(1)
m=GPT2Model.from_pretrained(sys.argv[1],local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval()
x=torch.tensor([[464,2068,318,257,1332,286,1478]],dtype=torch.long)
with torch.inference_mode(): baseline=m(input_ids=x,use_cache=False).last_hidden_state.clone()
observed=[]; hooks=[]
for i in range(2):
 for module in [m.h[i],m.h[i].ln_1,m.h[i].ln_2,m.h[i].attn.c_attn,m.h[i].attn.c_proj,m.h[i].mlp.c_fc,m.h[i].mlp.act,m.h[i].mlp.c_proj]:
  hooks.append(module.register_forward_hook(lambda mod,inp,out: observed.append(1)))
old=F.softmax; count=[0]
def capture(v,*args,**kw):
 y=old(v,*args,**kw)
 if sys._getframe(1).f_code is modeling_gpt2.eager_attention_forward.__code__: count[0]+=1; v.detach().clone(); y.detach().clone()
 return y
F.softmax=capture
try:
 with torch.inference_mode(): instrumented=m(input_ids=x,use_cache=False).last_hidden_state.clone()
finally:
 F.softmax=old
 for h in hooks: h.remove()
assert torch.equal(baseline,instrumented) and count[0]==12 and len(observed)==16
print('PASS identical full-model float32 output, 12 native softmax calls, 16 module hooks')
