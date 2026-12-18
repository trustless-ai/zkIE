#!/usr/bin/env python3
"""Exact rational checks for parity ties, strict counterexamples and row freedom."""
from fractions import Fraction as F
from itertools import product

def rne(x):
 n,d=x.numerator,x.denominator;q=n//d;r=n-q*d
 return q+int(2*r>d or (2*r==d and q%2))
assert rne(F(1,2))==0 and rne(F(3,2))==2
assert rne(F(-1,2))==0 and rne(F(-3,2))==-2
for t in (0,4,8,16,27):
 x=F(7,16*2**t);h=F(1,2**(t+3))
 # sigmoid(2x)-1/2 = tanh(x)/2 >= x/2 - x^3/6 > 3h/2.
 # quantized input is (0,0); centered output integer is exactly 2^(b-1).
 assert x<F(1,2**(t+1)) and x/2-x**3/6>3*h/2

def maximum(center,scale):
 k=scale-sum(center);p=sum(v<scale for v in center);m=sum(v>0 for v in center);u=len(center)
 if k>p or -k>m:return None
 cap=min(u,2*p-k,2*m+k);return cap-((cap-k)&1)
for n in range(1,6):
 for center in product(range(5),repeat=n):
  opts=[[d for d in (-1,0,1) if 0<=c+d<=4] for c in center]
  v=[sum(abs(d) for d in ds) for ds in product(*opts) if sum(center)+sum(ds)==4]
  assert maximum(center,4)==(max(v) if v else None),(center,maximum(center,4),v)
print("PASS exact rational tie/counterexamples and exhaustive bounded row-freedom tests")
# A nonempty fixed Boolean mask is part of the mathematical domain; masked
# sentinels never become field integers. Check guard behavior independently.
import math

def valid_row(values,mask):
 if len(values)!=len(mask) or not any(mask):raise ValueError("empty mask")
 if not all(math.isfinite(x) for x,m in zip(values,mask) if m):raise ValueError("non-finite valid input")
 return [x for x,m in zip(values,mask) if m]
assert valid_row([-1000.,1000.,float("-inf")],[True,True,False])==[-1000.,1000.]
assert valid_row([-3.],[True])==[-3.]
for values,mask in (([0.],[False]),([float("nan")],[True]),([float("inf")],[True])):
 try:valid_row(values,mask);raise AssertionError("invalid domain accepted")
 except ValueError:pass
print("PASS mask, nonfinite and one-element domain guards")
import numpy as np
for row in ([1000.,-1000.],[-1000.,1000.],[-3.]):
 z=np.asarray(row,dtype=np.longdouble);e=np.exp(z-np.max(z));v=e/e.sum();assert np.isfinite(v).all() and np.abs(v.sum()-1)<np.longdouble("1e-18")
print("PASS stable extreme-logit and one-item numerical rows")
