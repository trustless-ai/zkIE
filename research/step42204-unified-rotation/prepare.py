"""Freeze standard transforms and validate real-weight float equivalence first."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from rotation import *
from common.gpt2 import WEIGHTS_SHA,sha,capture,bits
from common.dataset import load_cases,dump,balanced_shards
from common.metrics import summary,errors
import argparse,time,hashlib,subprocess

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--snapshot',type=Path,required=True);ap.add_argument('--fixtures',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    assert sha(a.snapshot/'model.safetensors')==WEIGHTS_SHA
    import torch
    from transformers import GPT2Model
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    model=GPT2Model.from_pretrained(str(a.snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval()
    assert model.config.activation_function=='gelu_new' and model.config.layer_norm_epsilon==1e-5
    state=model.state_dict();hi,hf=head_parameters(state)
    np.savez(a.out/'head.npz',**hi)
    np.savez(a.out/'original-head.npz',embedding=quantize(raw(state,'wte.weight')),position=quantize(raw(state,'wpe.weight')),gamma=quantize(raw(state,'ln_f.weight')),beta=quantize(raw(state,'ln_f.bias')))
    enc=[];fp={}
    for mode in MODES:
        fp[mode]=[]
        for i in range(12):
            f,p=fuse(state,i,mode);fp[mode].append(f)
            np.savez(a.out/f'{mode}-{i}.npz',**{k:v for k,v in p.items() if v is not None})
            for k,v in p.items():
                if isinstance(v,np.ndarray):enc.append(dict(mode=mode,layer=i,parameter=k,shape=list(v.shape),min=int(v.min()),max=int(v.max()),bits=bits(v.min(),v.max()),sha256=hashlib.sha256(v.astype('<i8').tobytes()).hexdigest()))
    cases=load_cases(a.fixtures/'cases.json');dump(a.out/'shards.json',balanced_shards(cases,4))
    dump(a.out/'encoding.json',enc)
    dump(a.out/'config.json',dict(r1='Q3 tensor normalized Sylvester H256, row vectors',r2='head-local normalized Sylvester H64',r3='head-local normalized Sylvester H64',seed=None,calibration_fit=False,probability_bits=[15]*11+[12],residual_bits=12,head='shared rotated WTE + dense final affine; fused alternative measured',cases_sha=sha(a.fixtures/'cases.json'),head_arrays={k:dict(shape=list(v.shape),bytes=v.nbytes,sha256=hashlib.sha256(v.astype('<i8').tobytes()).hexdigest()) for k,v in hi.items()}))
    # No calibration fitting: standard transforms frozen before selected checks.
    model.double();chosen=[c for c in cases if c['name'] in ['historical-code-16','historical-code-512','historical-prose-500','new-prose-00','new-repeated-07']]
    assert len(chosen)==5
    checks=[]
    for case in chosen:
        t=time.monotonic();native,_,logits=capture(model,case['tokens'])
        for mode in MODES[1:]:
            hidden,fl,tl=float_run(case['tokens'],fp[mode],hf)
            layers=[]
            for i,x in enumerate(hidden):
                expected=rotate(native[i]['block.output'][0]);np.testing.assert_allclose(x,expected,rtol=1e-10,atol=1e-8)
                layers.append(errors(x-expected))
            np.testing.assert_allclose(fl,logits,rtol=1e-10,atol=1e-8);np.testing.assert_allclose(tl,logits,rtol=1e-10,atol=1e-8)
            checks.append(dict(case=case['name'],mode=mode,layers=layers,fused=summary(fl,logits),shared=summary(tl,logits)))
        print('float_equivalent',case['name'],round(time.monotonic()-t,2),flush=True)
    dump(a.out/'float-equivalence.json',checks)
    files=sorted(a.out.glob('*.npz'))+[a.out/'config.json',a.out/'encoding.json',a.out/'shards.json']
    dump(a.out/'manifest.json',dict(source_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),checkpoint=a.snapshot.name,weights_sha=WEIGHTS_SHA,cases_sha=sha(a.fixtures/'cases.json'),files={p.name:sha(p) for p in files},float_tolerance=dict(rtol=1e-10,atol=1e-8),float_cases=len(chosen),numpy=np.__version__,torch=torch.__version__))
if __name__=='__main__':main()
