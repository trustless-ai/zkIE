#!/usr/bin/env python3
"""Measure same-forward V magnitudes and exact fractional bits by split and layer."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import argparse,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--calibration',type=Path,required=True);p.add_argument('--validation',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args(); spec=importlib.util.spec_from_file_location('analyze',Path(__file__).resolve().parent.parent/'gpt2-calibration'/'analyze.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m); result={}
for split,root in [('calibration',a.calibration),('validation',a.validation)]:
 manifest=json.loads((root/'manifest.json').read_text())
 for case in manifest['cases']:
  if case['split']!=split:continue
  with np.load(root/case['path']) as d:
   for l in range(2):
    x=d[f'layer{l}.attn.c_attn.v'];k=f'{split}|{l}';v=result.setdefault(k,{'max_abs':0.,'max_fractional_bits':0,'values':0});v['max_abs']=max(v['max_abs'],float(np.abs(x).max()));v['max_fractional_bits']=max(v['max_fractional_bits'],int(m.frac_bits(x).max()));v['values']+=int(x.size)
a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
