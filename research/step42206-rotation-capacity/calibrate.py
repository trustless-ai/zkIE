"""Extended sequential calibration. Freeze before any held-out evaluation."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import sys,json,time,shutil,subprocess,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common import numeric as c
from common.rotated import real_parameters,quantize,zero_rms
from common.precision import select_port,encode_other,derived,TARGETS
from common.block import block
from common.dataset import load_cases,dump,balanced_shards
from common.gpt2 import sha,WEIGHTS_SHA
MODES=('r1','r1r2','r1r2r3')

def main():
    ap=argparse.ArgumentParser()
    for key in ['snapshot','fixtures','tables','previous','out']:ap.add_argument('--'+key,type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    assert not (a.out/'manifest.json').exists(),'frozen config exists'
    import torch
    from transformers import GPT2Model
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert sha(a.snapshot/'model.safetensors')==WEIGHTS_SHA
    cases=load_cases(a.fixtures/'cases.json');cal=[v for v in cases if v['split']=='calibration'];assert len(cases)==477 and len(cal)==48
    model=GPT2Model.from_pretrained(str(a.snapshot),local_files_only=True,use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval();state=model.state_dict()
    head=dict(np.load(a.previous/'head.npz'));shutil.copy2(a.previous/'head.npz',a.out/'head.npz')
    exp={f:np.fromfile(a.tables/f'exp-q14-q{f}.i64le',dtype='<i8') for f in (12,15)}
    gt=np.fromfile('/data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le',dtype='<i8')
    configs=[];historical=[]
    for mode in MODES:
        xs=[c.add(head['embedding'][v['tokens']],head['position'][:len(v['tokens'])]) for v in cal]
        for layer in range(12):
            start=time.monotonic();fp=real_parameters(state,layer,mode);pb=12 if layer==11 else 15
            old=dict(np.load(a.previous/f'{mode}-{layer}.npz'))
            # Verify extraction did not change any archived fixed-fusion encoding.
            for k,v in fp.items():np.testing.assert_array_equal(quantize(v,(48 if layer==11 else 51) if k=='bo' else 12),old[k])
            historical.append(dict(mode=mode,layer=layer,all_encoded_parameters_equal=True))
            norms=[zero_rms(x) for x in xs];ports=[];enc={}
            for j,bits in enumerate(TARGETS):
                w,b,info=select_port(norms,fp['wq'][:,j*768:(j+1)*768],fp['bq'][j*768:(j+1)*768],bits)
                enc['wq'+str(j)]=w;enc['bq'+str(j)]=b;ports.append(info)
            fs=[p['fraction_bits'] for p in ports];enc.update(encode_other(fp,fs,pb))
            np.savez(a.out/f'{mode}-{layer}.npz',**enc)
            enc.update(g1=None,b1=None,g2=None,b2=None)
            xs=[block(x,enc,exp[pb],gt,lambda *args:None,pb,zero_rms)[0] for x in xs]
            configs.append(dict(mode=mode,layer=layer,ports=ports,derived=derived(fs,pb),seconds=time.monotonic()-start))
            print('calibrated',mode,layer,fs,round(time.monotonic()-start,2),flush=True)
    dump(a.out/'config.json',dict(rule='highest Q12..Q24 with signed29/29/28 and predeclared15/16 calibration margin; no held-out fitting',calibration=[v['name'] for v in cal],layers=configs,production_changed=False))
    dump(a.out/'historical-fusion-check.json',historical);dump(a.out/'shards.json',balanced_shards(cases,4))
    files=sorted(a.out.glob('*.npz'))+[a.out/'config.json',a.out/'shards.json',a.out/'historical-fusion-check.json']
    dump(a.out/'manifest.json',dict(source_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),cases_sha=sha(a.fixtures/'cases.json'),weights_sha=WEIGHTS_SHA,prior_manifest_sha=sha(a.previous/'manifest.json'),files={p.name:sha(p) for p in files},tables={f:sha(a.tables/f'exp-q14-q{f}.i64le') for f in (12,15)},gelu_sha=sha('/data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le'),frozen_before_evaluation=True))
if __name__=='__main__':main()
