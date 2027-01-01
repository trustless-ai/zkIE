"""Research integer interval arithmetic; does not amend production constraints."""
import math
import numpy as np
CENTER=((1<<64)-(1<<32))//2

def ceil_sqrt(n):
    r=math.isqrt(int(n));return r+(r*r<int(n))

def normalization_column_intervals(weight,bias):
    """z0=0; ||z*B||2<T; L=floor(z*B/4096). Directional Floor error.

    Assumes actual integer Scheme A computation, or separately established
    equivalent energy/floor obligations. Does not certify an input contract.
    """
    t=math.isqrt(768<<48);w=np.asarray(weight,dtype=object)[1:];b=np.asarray(bias,dtype=object)
    rad=np.array([(ceil_sqrt(t*t*int(v))+4095)//4096 for v in (w*w).sum(0)],dtype=object)
    positive=np.maximum(w,0).sum(0);negative=-np.minimum(w,0).sum(0)
    return b-rad-positive,b+rad+negative

def linear_intervals(lo,hi,w,b):
    w=np.asarray(w,dtype=object);pos=np.maximum(w,0);neg=np.minimum(w,0)
    return np.asarray(lo,dtype=object)@pos+np.asarray(hi,dtype=object)@neg+b,np.asarray(hi,dtype=object)@pos+np.asarray(lo,dtype=object)@neg+b

def interval_rescale(lo,hi,shift):
    if shift<=0:raise ValueError('downscale only')
    h=1<<(shift-1);a=1<<shift
    return (int(lo)+h)//a,(int(hi)+h)//a

def rescale_admission(lo,hi,shift):
    """Mirror pinned Graph::from_source_bound's symmetric config and Core checks.

    Arithmetic predicates only; never calls a verifier or bypasses validation.
    Reports the existing61-bit guard separately from its other checks.
    """
    lo,hi=int(lo),int(hi);m=max(abs(lo),abs(hi));d=1<<shift;h=d//2
    q=(m+d-1)//d;b=max(q.bit_length()+1,2);qlo=-(1<<(b-1));qhi=qlo+(1<<b)-1
    plo=qlo*d-h;phi=qhi*d+d-1-h;n=b+shift
    return dict(shift=shift,quotient_bits=b,numerator_bits=n,quotient_min=qlo,quotient_max=qhi,numerator_min=plo,numerator_max=phi,offset=h,remainder_min=0,remainder_max=d-1,
        guard61=n<=61,core_range_width=n<=62 and b<=62,
        centered_endpoints=plo>=-CENTER and phi<=CENTER,
        centered_difference=phi-plo<=CENTER,
        linked_source=lo>=-CENTER and hi<=CENTER and lo-phi>=-CENTER and hi-plo<=CENTER,
        source_within_reconstructed=lo>=plo and hi<=phi,
        actual_rounded_min=(lo+h)//d,actual_rounded_max=(hi+h)//d,
        source_plus_offset_centered=lo+h>=-CENTER and hi+h<=CENTER)

def normalizer_input_capacity(bound):
    s=767*int(bound)**2;rad=s+128849;t=math.isqrt(768<<48);d=math.isqrt(rad)+1
    return dict(input_abs_bound=int(bound),square_sum_bound=s,radicand_bound=rad,radicand_centered=rad<=CENTER,reciprocal_positive_sufficient=d<=t)
