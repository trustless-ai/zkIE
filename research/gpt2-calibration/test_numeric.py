#!/usr/bin/env python3
import numpy as np
from analyze import frac_bits
x=np.array([0.,-0.,1.,-2.,0.5,-0.125,1.5,np.nextafter(np.float32(0),np.float32(1)),np.float32(2**-126),np.float32(1+2**-23)],dtype=np.float32)
expect=[0,0,0,0,1,3,1,149,126,23]
assert frac_bits(x).tolist()==expect, (frac_bits(x),expect)
assert np.rint([.5,1.5,2.5,3.5,-.5,-1.5]).tolist()==[0.,2.,2.,4.,-0.,-2.]
print('PASS exact binary32 fractional bits, signed zero, subnormal, RNE ties')
rng=np.random.default_rng(7201); raw=rng.integers(0,2**32,10000,dtype=np.uint32); vals=raw.view(np.float32); vals=vals[np.isfinite(vals)]; actual=frac_bits(vals)
expected=[float(v).as_integer_ratio()[1].bit_length()-1 for v in vals]
assert actual.tolist()==expected
print("PASS 10000 random binary32 encodings against exact Python integer ratios")
