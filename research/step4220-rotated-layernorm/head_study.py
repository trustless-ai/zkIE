#!/usr/bin/env python3
"""Static encoded-array/storage/capacity accounting; no model execution or proof."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import argparse,json,math,time
from pathlib import Path
import numpy as np
from no_inverse import head_parameters,SCALE_NUMERATOR,fused_parameters,zero_rms,add,matmul,rescale
from capacity import analyze_layer,normalized_linear,NORM_BOUND

def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--full',type=Path,required=True);a=p.parse_args()
    import torch
    from transformers import GPT2Model
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    model=GPT2Model.from_pretrained(str(a.snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.float32).eval()
    h,f=head_parameters(model.state_dict());e=h['embedding'];w=h['fused_weight'];t=h['tied_transform'];b=h['tied_bias'];bound=math.ceil(SCALE_NUMERATOR/4096)
    # Static tensors fit int64; checked sum products here are below int64.
    def abs_column_sum(x):
        assert int(np.abs(x).max())*x.shape[0]<(1<<63)
        return np.abs(x).sum(axis=0)
    fl1=abs_column_sum(w);fbound=fl1.astype(object)*bound+np.abs(h['fused_bias']).astype(object)
    tl1=abs_column_sum(t);abound=(tl1.astype(object)*bound+4095)//4096+np.abs(b).astype(object)
    el1=np.abs(e).sum(axis=1);tbound=el1.astype(object)*max(abound)
    maxlog=lambda x:int(max(x))
    result=dict(normalized_abs_bound=bound,shared_embedding_head_same_storage=bool(np.shares_memory(e,e.T)),
        fused_weight_equals_tied_transpose=bool(np.array_equal(w,e.T)),
        differing_encoded_entries=int(np.count_nonzero(w!=e.T)),total_entries=w.size,
        embedding_bytes=e.nbytes,fused_extra_bytes=w.nbytes+h['fused_bias'].nbytes,
        tied_extra_bytes=t.nbytes+b.nbytes,
        last_token_fused_multiply_adds=int(w.size),last_token_tied_multiply_adds=int(t.size+e.size),
        tied_additional_rescale_elements=768,tied_transform_dimension=[768,768],
        fused_head_static_q24_abs_bound=maxlog(fbound),tied_affine_static_q12_abs_bound=maxlog(abound),
        tied_head_static_q24_abs_bound=maxlog(tbound),goldilocks_center=((1<<64)-(1<<32))//2,
        fused_weight_quantization_max=float(np.max(np.abs(w/4096-f['fused_weight']))),
        rotated_wte_quantization_max=float(np.max(np.abs(e/4096-f['embedding']))),
        tied_transform_quantization_max=float(np.max(np.abs(t/4096-f['tied_transform']))),
        scope='static encoded arrays and conditional arithmetic bounds; no proof or PCS counts measured')
    result['fused_head_l2_q24_abs_bound']=max(normalized_linear(w,h['fused_bias'],1)[0])
    result['normalized_l2_bound']=NORM_BOUND
    result['layers']=[analyze_layer(fused_parameters(model.state_dict(),i)[1],i) for i in range(12)]
    timings=[]
    for case in sorted(a.full.iterdir()):
        if not (case/'summary.json').exists():continue
        l=zero_rms(np.load(case/'hidden-11.npy')[-1:])
        def fused():return add(matmul(l,h['fused_weight']),h['fused_bias'])[0]
        def tied():return matmul(add(rescale(matmul(l,h['tied_transform']),12,False),h['tied_bias']),h['embedding'].T)[0]
        np.testing.assert_array_equal(fused(),np.load(case/'logits-fused-q24.npy'))
        np.testing.assert_array_equal(tied(),np.load(case/'logits-tied-q24.npy'))
        measured={'fused':[],'tied':[]}
        for repeat in range(3):
            for name,fn in ([('fused',fused),('tied',tied)] if repeat%2==0 else [('tied',tied),('fused',fused)]):
                start=time.perf_counter();fn();measured[name].append(time.perf_counter()-start)
        timings.append(dict(case=case.name,seconds=measured,scope='last-token integer head only; excludes common final normalization/static setup; warmed three samples'))
    result['head_timings']=timings
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='layers'}))
if __name__=='__main__':main()
