"""Freeze supplemental long calibration/test stimuli before any inference."""
import sys,json,argparse,random,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.dataset import load_cases,dump,token_sha
from common.gpt2 import sha
GENRES=('prose','code','numbers','multilingual','random','repeat')

def generate(tokenizer,genre,length,seed):
    r=random.Random(seed)
    if genre=='random':return [r.randrange(50257) for _ in range(length)]
    if genre=='repeat':return [r.randrange(50257)]*length
    chunks=[];ids=[]
    while len(ids)<length:
        n=r.randrange(1000000);m=r.randrange(1,10000)
        if genre=='prose':s=f'The survey team recorded station {n} near the river. They compared {m} observations, discussed uncertainty and planned the next journey. '
        elif genre=='code':s=f'def sample_{n}(items):\n    total = {m}\n    for value in items:\n        total += value * {r.randrange(1,99)}\n    return total\n\n'
        elif genre=='numbers':s=f'{n} + {m} = {n+m}; {n}/{m}; -{n}.{m:04d}; 0x{n:x}\n'
        else:s=f'观测站{n}记录了{m}个样本。 Bonjour, les données sont comparées. البيانات متنوعة. 日本語の記録です。 Datos y mediciones. '
        chunks.append(s);ids=tokenizer.encode(''.join(chunks),add_special_tokens=False)
    return ids[:length]

def extend(old,tokenizer):
    cases=[dict(x) for x in old];seen={tuple(x['tokens']) for x in old}
    for split,base in [('calibration',422060000),('new_holdout',422069000)]:
        for gi,genre in enumerate(GENRES):
            for length in (512,1024):
                for rep in range(2):
                    seed=base+gi*100+length+rep*10000
                    ids=generate(tokenizer,genre,length,seed)
                    if tuple(ids) in seen:raise ValueError('duplicate frozen sequence; dataset construction must stop')
                    seen.add(tuple(ids))
                    cases.append(dict(name=f's26-{split}-{genre}-{length}-{rep}',group=genre,split=split,tokens=ids,seed=seed,source='step42206 deterministic synthetic '+genre,cohort='extended_calibration' if split=='calibration' else 'long_holdout'))
    return cases

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--old',type=Path,required=True);ap.add_argument('--snapshot',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    from transformers import AutoTokenizer
    a.out.mkdir(parents=True,exist_ok=True);assert not (a.out/'cases.json').exists()
    old=load_cases(a.old);assert len(old)==429
    cases=extend(old,AutoTokenizer.from_pretrained(str(a.snapshot),local_files_only=True))
    dump(a.out/'cases.json',cases);load_cases(a.out/'cases.json')
    dump(a.out/'dataset-manifest.json',dict(old_sha=sha(a.old),cases_sha=sha(a.out/'cases.json'),old_preserved=cases[:429]==old,calibration_count=sum(v['split']=='calibration' for v in cases),cases=[dict(name=v['name'],split=v['split'],cohort=v.get('cohort','historical'),group=v['group'],length=len(v['tokens']),seed=v.get('seed'),source=v.get('source','historical pinned archive'),token_sha=token_sha(v['tokens'])) for v in cases],note='original independent data was used by previous research, not newly unseen; supplemental long test is not calibration; no inference-dependent selection'))
if __name__=='__main__':main()
