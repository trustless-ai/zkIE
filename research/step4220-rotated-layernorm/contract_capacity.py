"""Supplement compute-specific bounds with existing normalization tolerance."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import argparse,json
from pathlib import Path
from no_inverse import fused_parameters
from capacity import analyze_layer

def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    import torch
    from transformers import GPT2Model
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    m=GPT2Model.from_pretrained(str(a.snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.float32).eval()
    rows=[analyze_layer(fused_parameters(m.state_dict(),i)[1],i) for i in range(12)]
    a.out.write_text(json.dumps(rows,indent=2)+'\n')
    print('12 layer conditional capacity rows; no inference or proof')
if __name__=='__main__':main()
