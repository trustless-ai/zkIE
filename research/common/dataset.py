"""Frozen numeric datasets and explicit source/fixture provenance."""
import json,hashlib
from pathlib import Path
from common.gpt2 import sha

def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')

def load_cases(path):
    cases=json.loads(Path(path).read_text());seen=set()
    for c in cases:
        ids=c['tokens'];key=tuple(ids)
        assert key not in seen and 0<len(ids)<=1024
        assert all(isinstance(t,int) and 0<=t<50257 for t in ids)
        assert c['split'] in ['calibration','old_holdout','new_holdout']
        seen.add(key)
    return cases

def balanced_shards(cases,count):
    # Fixed before execution. Cost is dominated by long attention tensors.
    loads=[0]*count;out=[[] for _ in range(count)]
    for i in sorted(range(len(cases)),key=lambda i:(-len(cases[i]['tokens']),i)):
        j=min(range(count),key=lambda j:(loads[j],j));out[j].append(i)
        n=len(cases[i]['tokens']);loads[j]+=n*n+128*n
    return out

def token_sha(ids):return hashlib.sha256(bytes_from_ids(ids)).hexdigest()
def bytes_from_ids(ids):
    import numpy as np
    return np.asarray(ids,dtype='<i8').tobytes()
