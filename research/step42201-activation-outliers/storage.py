"""Offline observed width/orthogonal transform comparison, not formal bounds."""
from shared import *
from analyze import csvwrite
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',type=Path,required=True);p.add_argument('--traces',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[]
    for case in json.loads(a.cases.read_text()):
        x=np.load(a.traces/case['name']/'hidden-q12.npy');local=x.astype(float).copy();local[:,:,CHANNELS]=local[:,:,CHANNELS]@rotation.Q3
        globalx=rotation.rotate(x);variants={'original':x,'local_three_channels':np.rint(local).astype(np.int64),'global_768':np.rint(globalx).astype(np.int64)}
        for l in range(12):
            for name,v in variants.items():
                y=v[l];lo=int(y.min());hi=int(y.max());bits=c.bits(lo,hi)
                rows.append(dict(case=case['name'],group=case['group'],kind=case['kind'],layer=l,variant=name,min=lo,max=hi,signed_bits=bits,low_group_bits=bits,high_group_bits=bits,observed_uniform_bits=bits*y.size,roundtrip_max_q12_units=float(np.max(np.abs(rotation.rotate(v[l],True)-x[l]))) if name=='global_768' else (float(np.max(np.abs(v[l][:,CHANNELS]@rotation.Q3.T-x[l][:,CHANNELS]))) if name=='local_three_channels' else 0)))
            other=np.delete(x[l],CHANNELS,axis=1);special=x[l,:,CHANNELS];bother=c.bits(int(other.min()),int(other.max()));bspecial=c.bits(int(special.min()),int(special.max()))
            rows.append(dict(case=case['name'],group=case['group'],kind=case['kind'],layer=l,variant='mixed_three_channels',min=int(x[l].min()),max=int(x[l].max()),signed_bits=max(bother,bspecial),low_group_bits=bother,high_group_bits=bspecial,observed_uniform_bits=bother*other.size+bspecial*special.size,roundtrip_max_q12_units=0))
            first=x[l,:1];later=x[l,1:];bfirst=c.bits(int(first.min()),int(first.max()));blater=c.bits(int(later.min()),int(later.max()))
            rows.append(dict(case=case['name'],group=case['group'],kind=case['kind'],layer=l,variant='mixed_token0',min=int(x[l].min()),max=int(x[l].max()),signed_bits=max(bfirst,blater),low_group_bits=blater,high_group_bits=bfirst,observed_uniform_bits=bfirst*first.size+blater*later.size,roundtrip_max_q12_units=0))
    csvwrite(a.out/'width-strategies.csv',rows)
if __name__=='__main__':main()
