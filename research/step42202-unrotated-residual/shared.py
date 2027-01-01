"""Research composition reusing the original wide integer kernels."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import importlib.util,sys,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def load(name,path):
    s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
c=load('census18','research/step4218-numeric-census/census.py')
metrics=load('metrics20','research/step4220-rotated-layernorm/metrics.py')
def dump(path,x):Path(path).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def sha(path):return c.sha(path)

from common.block import block
