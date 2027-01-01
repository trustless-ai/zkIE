from shared import *
import argparse,random,collections

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--old',type=Path,required=True);ap.add_argument('--snapshot',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.snapshot,local_files_only=True);old=json.loads(a.old.read_text())
    calibration={f'{g}-{i:03}' for g in ['prose','code','numbers','multilingual','random','repeated'] for i in [2,5,43,46]}
    assert len(calibration)==24 and calibration.issubset({v['name'] for v in old})
    for case in old:
        case['length']=len(case['tokens'])
        case['split']='calibration' if case['name'] in calibration else 'old_holdout'
    rng=random.Random(4220307);seen={tuple(x['tokens']) for x in old};new=[]
    for g in ['prose','code','numbers','multilingual','random','repeated']:
        for i,n in enumerate([13,16,60,64,127,500,512,1024]):
            k=rng.randrange(tok.vocab_size)
            if g=='random':ids=[k]+[rng.randrange(tok.vocab_size) for _ in range(n-1)]
            elif g=='repeated':ids=[k]*n
            else:
                text={'prose':f'Independent archive {k}: a lighthouse keeper records tidal changes and uncertain measurements. ',
                      'code':f'class Ledger{k}:\n    def update(self, value):\n        return (value * 31 - {k}) // 7\n',
                      'numbers':' '.join(str(rng.randrange(-10000000,10000000)) for _ in range(40)),
                      'multilingual':f'独立检验 {k}。La forêt et les nombres. 日本語の記録。 العربية والأرقام. '}[g]
                unit=tok.encode(text,add_special_tokens=False);ids=[k]+(unit*((n+len(unit))//len(unit)))[:n-1]
            assert tuple(ids) not in seen;seen.add(tuple(ids));new.append(dict(name=f'new-{g}-{i:02}',group=g,length=n,tokens=ids,historical=False,split='new_holdout'))
    a.out.mkdir(parents=True,exist_ok=True);dump(a.out/'cases.json',old+new)
    dump(a.out/'split.json',dict(seed=4220307,calibration=sorted(calibration),counts=dict(collections.Counter(v['split'] for v in old+new)),new_first_ids=len(set(v['tokens'][0] for v in new)),all_unique_token_sequences=len(seen),no_test_refit=True,old_source_sha=sha(a.old)))
if __name__=='__main__':main()
