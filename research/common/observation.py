"""Research-only effective-token numeric observer; no production validation."""
import numpy as np
from common.ranges import range_row
from common.precision import TARGETS

class Observer:
    def __init__(self):self.layer=0;self.rows=[];self.channels=[];self.c=None
    def __call__(self,n,x,f):
        r=range_row(n,x,f);r['layer']=self.layer
        if n in ('q','k','v'):
            bits=TARGETS['qkv'.index(n)];r['target_signed_bits']=bits
            bad=(x<-(1<<(bits-1)))|(x>=(1<<(bits-1)))
            r['outside_elements']=int(np.count_nonzero(bad))
            if r['outside_elements']:
                r['first_violations']=[dict(head=int(h),token=int(t),channel=int(d),value=int(x[h,t,d])) for h,t,d in np.argwhere(bad)[:8]]
            # Shape heads,tokens,features; extrema by actual head/channel.
            self.channels.append(dict(layer=self.layer,kind=n,fraction_bits=f,min=x.min(1).tolist(),max=x.max(1).tolist()))
        if n in ('input','shared','output'):r['outside_signed22']=int(np.count_nonzero((x<-(1<<21))|(x>=(1<<21))))
        self.rows.append(r)
        if n=='softmax.c':self.c=x.copy()


class DetailedObserver(Observer):
    """Adds complete violating coordinates and channel counts for new studies."""
    def __init__(self):
        super().__init__();self.violations=[]
    def __call__(self,n,x,f):
        super().__call__(n,x,f)
        if n in ('q','k','v'):
            bits=TARGETS['qkv'.index(n)];bad=(x<-(1<<(bits-1)))|(x>=(1<<(bits-1)))
            self.rows[-1]['outside_channels']=int(np.count_nonzero(bad.any(1)))
            self.channels[-1]['outside_elements']=bad.sum(1).tolist()
            for h,t,d in np.argwhere(bad):
                self.violations.append(dict(layer=self.layer,kind=n,head=int(h),token=int(t),channel=int(d),value=int(x[h,t,d]),fraction_bits=f,target_bits=bits))
