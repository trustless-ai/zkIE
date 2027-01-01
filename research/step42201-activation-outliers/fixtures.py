"""Reproducible generated text/token strata plus separately labelled controls."""
from shared import *
import argparse,random,collections
SEED=4220101
LENGTHS=[8,13,16,31,60,64,96,128]
WORDS='river mountain forest ocean garden village city library museum airport school hospital laboratory market station bridge planet telescope camera violin piano painting sculpture poem novel history science geometry biology chemistry physics weather climate energy engine circuit robot sensor compiler database network server client package function matrix vector tensor number fraction calendar clock budget revenue copper silver carbon oxygen island valley desert glacier harbor bicycle train vessel satellite'.split()
LANG=['科学研究需要可复核的数据。我们讨论天气、历史和音乐。','La precisión numérica importa y cada observación necesita contexto.','日本語の文章と科学の記録を読みます。','العربية لغة جميلة والبحث يحتاج إلى بيانات.','Die Messung beschreibt eine ruhige Stadt und ihre Geschichte.','Les chercheurs comparent les nombres et expliquent leurs observations.']
def generate(tok):
    rng=random.Random(SEED);cases=[];seen=set()
    def add(name,ids,group,kind='base',**kw):
        ids=list(map(int,ids));key=tuple(ids)
        if kind=='base' and key in seen:raise AssertionError('duplicate base sequence')
        if kind=='base':seen.add(key)
        cases.append(dict(name=name,group=group,kind=kind,length=len(ids),first_id=ids[0],tokens=ids,**kw))
    for group in ['prose','code','numbers','multilingual','random','repeated']:
        for i in range(50):
            n=LENGTHS[i%len(LENGTHS)] if i<44 else [128,256,500,512,997,1024][i-44]
            a,b,d=rng.sample(WORDS,3)
            if group=='prose':text=f'{a.capitalize()} observations describe {b} near the {d}. The researcher {i} compares {rng.randrange(100000)} measurements and explains a different conclusion. '
            elif group=='code':text=f'{a}_{i} = {rng.randrange(10000)}\ndef {b}(value):\n    return (value * {i+3} + {rng.randrange(500)}) % {101+i}\n# test {d}\n'
            elif group=='numbers':text=f'{rng.randrange(-999999,999999)} {i}. Data: '+', '.join(str(rng.uniform(-1000,1000)) for _ in range(20))+'; '
            elif group=='multilingual':text=f'{i}: {a} '+LANG[i%6]+f' {rng.randrange(100000)} '+LANG[(i+2)%6]
            else:text=''
            if group=='random':ids=[rng.randrange(tok.vocab_size) for _ in range(n)]
            elif group=='repeated':ids=[rng.sample(range(tok.vocab_size),1)[0]]*n
            else:
                unit=tok.encode(text,add_special_tokens=False);ids=(unit*((n+len(unit)-1)//len(unit)))[:n]
            add(f'{group}-{i:03}',ids,group)
    # Paired controls are not counted as independent base samples.
    for j in range(12):
        first=rng.randrange(tok.vocab_size);suffix=[rng.randrange(tok.vocab_size) for _ in range(63)]
        anchor=[first]+suffix
        add(f'pair-{j:02}-anchor',anchor,'paired','paired',pair=j,role='anchor')
        add(f'pair-{j:02}-first',[rng.randrange(tok.vocab_size)]+suffix,'paired','paired',pair=j,role='replace_first')
        add(f'pair-{j:02}-suffix',[first]+[rng.randrange(tok.vocab_size) for _ in range(63)],'paired','paired',pair=j,role='replace_suffix')
        add(f'pair-{j:02}-repeat',[first]*64,'paired','paired',pair=j,role='repeat')
        moved=anchor.copy();moved[0],moved[31]=moved[31],moved[0]
        add(f'pair-{j:02}-moved',moved,'paired','paired',pair=j,role='swap_first_position31')
        add(f'pair-{j:02}-long',anchor+[rng.randrange(tok.vocab_size) for _ in range(64)],'paired','paired',pair=j,role='extend_prefix')
    assert len(seen)==300
    return cases

def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.snapshot,local_files_only=True,trust_remote_code=False)
    cases=generate(tok);a.out.mkdir(parents=True,exist_ok=True);dump(a.out/'cases.json',cases)
    groups={}
    for g in sorted(set(x['group'] for x in cases)):
        rows=[x for x in cases if x['group']==g];groups[g]=dict(count=len(rows),unique_first_ids=len(set(x['first_id'] for x in rows)),first_id_counts=dict(collections.Counter(x['first_id'] for x in rows)),length_counts=dict(collections.Counter(x['length'] for x in rows)))
    dump(a.out/'fixture-summary.json',dict(seed=SEED,total=len(cases),base_unique=300,paired=72,groups=groups,case_file_sha256=sha(a.out/'cases.json'),
        scope='Generated independent RNG draws/stratified templates, not an IID natural-language corpus. Repeated tokens and paired variants explicitly identified. No historical cases counted as bases.'))
    print(len(cases),groups)
if __name__=='__main__':main()
