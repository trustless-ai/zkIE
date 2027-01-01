from shared import *
import argparse,time,subprocess

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--snapshot',type=Path,required=True);ap.add_argument('--fixtures',type=Path,required=True);ap.add_argument('--tables',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--mode',choices=MODES,required=True);a=ap.parse_args()
    state,exp,gt=setup(a.snapshot,a.tables);cases=[x for x in json.loads((a.fixtures/'cases.json').read_text()) if x['split']=='calibration'];assert len(cases)==24
    wte=c.quantize(state['wte.weight'].numpy());wpe=c.quantize(state['wpe.weight'].numpy());xs=[c.add(wte[v['tokens']],wpe[:v['length']]) for v in cases];configs=[];start=time.monotonic();a.out.mkdir(parents=True,exist_ok=True)
    for layer in range(12):
        p=c.parameters(state,layer);lo=np.full((3,768),np.iinfo(np.int64).max);hi=-lo.copy()
        for x in xs:
            ln=c.layer_norm(x,p['g1'],p['b1']);qkv=c.add(c.matmul(ln,p['wq']),c.mul(p['bq'],4096)).reshape(len(x),3,768)
            lo=np.minimum(lo,qkv.min(0));hi=np.maximum(hi,qkv.max(0))
        cfg=choose(lo,hi,a.mode) if a.mode not in ['baseline','remove_bias'] else identity()
        p,enc=transformed(state,layer,a.mode,cfg);cfg['encoding']=enc;afterlo=lo.copy()*0+np.iinfo(np.int64).max;afterhi=-afterlo.copy()
        for j,x in enumerate(xs):
            y,st=block(x,p,exp[12 if layer==11 else 15],gt,lambda *args:None,prob_bits=12 if layer==11 else 15)
            qkv=st['qkv'].reshape(len(x),3,768);afterlo=np.minimum(afterlo,qkv.min(0));afterhi=np.maximum(afterhi,qkv.max(0));xs[j]=y;del st
        cfg['calibration_after']={'min':afterlo.tolist(),'max':afterhi.tolist()};configs.append(cfg)
        print(a.mode,'layer',layer,'centers',sum(v!=0 for v in cfg['center_q24']),'d',sum(v!=1 for v in cfg['d']),'e',sum(v!=1 for v in cfg['e']),round(time.monotonic()-start,2),flush=True)
    dump(a.out/(a.mode+'.json'),dict(mode=a.mode,source_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),cases_sha=sha(a.fixtures/'cases.json'),calibration_cases=[v['name'] for v in cases],layers=configs,seconds=time.monotonic()-start,weights=c.WEIGHTS_SHA))
if __name__=='__main__':main()
