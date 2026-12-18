#!/usr/bin/env python3
"""Bounded GPT-2 attention calibration. Run under a dedicated coord grant only."""
import argparse, hashlib, json, os, struct, subprocess, sys
from pathlib import Path

REV = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
SOURCE_HASH = 'c1faf43c893763e30998f5a7a47795c6e19bfc2cd46c7875cd21a0c453b855d9'
CARD_HASH = '0fcd631078093c2aa1d93438b898320b8a1167784e2a1ab37b8016e9de8b3c2e'
TOKENIZER_HASH = '8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6'

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--snapshot', type=Path, required=True)
    p.add_argument('--tokens512', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--threads', type=int, choices=range(1,5), default=2)
    a=p.parse_args()
    if a.snapshot.name != REV or not a.output_dir.is_absolute() or a.output_dir.exists():
        p.error('pinned snapshot and a new absolute output directory required')
    if digest(a.tokens512)!=SOURCE_HASH or digest(a.snapshot/'README.md')!=CARD_HASH or digest(a.snapshot/'tokenizer.json')!=TOKENIZER_HASH:
        raise ValueError('source digest mismatch')
    raw=a.tokens512.read_bytes()
    if len(raw)!=2048: raise ValueError('expected 512 int32 token IDs')
    historical=list(struct.unpack('<512i', raw))
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(a.snapshot/'tokenizer.json'))
    card=tokenizer.encode((a.snapshot/'README.md').read_text(encoding='utf-8'), add_special_tokens=False).ids
    if len(card)<128: raise ValueError('model card too short')
    root=Path(__file__).resolve().parent
    capture=root/'capture_attention.py'; analyze=root/'analyze_attention.py'
    a.output_dir.mkdir(parents=False,exist_ok=False)
    index={'scope':'observational float32 GPT-2 attention; not proof or full distribution', 'snapshot_revision':REV,'existing_512_sha256':SOURCE_HASH,'model_card_sha256':CARD_HASH,'tokenizer_sha256':TOKENIZER_HASH,'capture_script_sha256':digest(capture),'analysis_script_sha256':digest(analyze),'driver_sha256':digest(Path(__file__)),'tokenizer_version':__import__('tokenizers').__version__,'threads':a.threads,'cases':[]}
    # Two distinctly sourced sequences; all four sizes use their common prefix.
    for source,ids in [('existing_generated',historical),('snapshot_model_card',card)]:
        for n in (16,32,64,128):
            label=f'{source}-{n}'; token_file=a.output_dir/(label+'.i32')
            token_bytes=struct.pack('<'+'i'*n,*ids[:n]); token_file.write_bytes(token_bytes)
            token_hash=hashlib.sha256(token_bytes).hexdigest()
            case=a.output_dir/label; analysis=a.output_dir/(label+'-analysis.json')
            with (a.output_dir/(label+'.log')).open('x') as log:
                subprocess.run([sys.executable,'-B',str(capture),'--snapshot',str(a.snapshot),'--tokens',str(token_file),'--tokens-sha256',token_hash,'--output-dir',str(case),'--threads',str(a.threads),'--seed','0'],check=True,stdout=log,stderr=subprocess.STDOUT,env=os.environ)
                subprocess.run([sys.executable,'-B',str(analyze),'--capture-dir',str(case),'--output-json',str(analysis)],check=True,stdout=log,stderr=subprocess.STDOUT,env=os.environ)
            # Preserve source arrays and exact coordinates for reproducible domain failures.
            import numpy as np
            samples=[]; total=0
            with np.load(case/'attention.npz',allow_pickle=False) as z:
                for layer in range(12):
                    arr=z[f'layer_{layer:02d}_scores']
                    for head in range(12):
                        for row in range(n):
                            values=arr[0,head,row,:row+1].astype(np.float64)
                            maximum=float(values.max())
                            for column in np.flatnonzero(values-maximum < -16.0):
                                total+=1
                                if len(samples)<32:
                                    samples.append({'layer':layer,'head':head,'row':row,'column':int(column),'score':float(values[column]),'row_max':maximum,'difference':float(values[column]-maximum)})
            d=json.loads(analysis.read_text())
            if total!=d['table_domain']['out_of_domain_count']: raise RuntimeError('outlier count disagreement')
            entry={'name':label,'source':source,'source_offset_tokens':0,'token_sha256':token_hash,'token_count':n,'capture_npz_sha256':digest(case/'attention.npz'),'capture_manifest_sha256':digest(case/'manifest.json'),'analysis_sha256':digest(analysis),'outlier_count':total,'first_outliers':samples}
            index['cases'].append(entry)
            (a.output_dir/'index.partial.json').write_text(json.dumps(index,indent=2,allow_nan=False)+'\n')
            print(json.dumps({'case':label,'outliers':total,'token_sha256':token_hash}),flush=True)
    with (a.output_dir/'index.json').open('x') as f: json.dump(index,f,indent=2,allow_nan=False); f.write('\n')

if __name__=='__main__': main()
