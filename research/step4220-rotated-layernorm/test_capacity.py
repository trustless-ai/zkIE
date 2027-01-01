import math
import unittest
import numpy as np
from capacity import ceil_sqrt, normalized_linear, weighted_linear, COORD_BOUND, NORM_BOUND
from no_inverse import zero_rms, EPSILON, SCALE_NUMERATOR

class CapacityTests(unittest.TestCase):
    def test_exact_root_ceiling(self):
        for n in [0,1,2,3,4,2**100-1,2**100,2**100+1]:
            r=ceil_sqrt(n)
            self.assertGreaterEqual(r*r,n)
            if r:self.assertLess((r-1)**2,n)
    def test_encoded_linear_bounds(self):
        rng=np.random.default_rng(9)
        w=rng.integers(-20,21,(768,5),dtype=np.int64)
        b=rng.integers(-100,101,5,dtype=np.int64)
        bounds,box=normalized_linear(w,b,4096)
        for x in [rng.integers(-2**21,2**21,(4,768),dtype=np.int64),np.zeros((1,768),dtype=np.int64)]:
            l=zero_rms(x)
            self.assertLessEqual(int(np.abs(l).max()),COORD_BOUND)
            for row in l:
                self.assertLessEqual(sum(int(v)**2 for v in row),NORM_BOUND**2)
                for j in range(5):
                    y=sum(int(v)*int(q) for v,q in zip(row,w[:,j]))+int(b[j])*4096
                    self.assertLessEqual(abs(y),bounds[j])
                    self.assertLessEqual(bounds[j],box[j])
    def test_weighted_bound_and_wide_arithmetic(self):
        w=np.array([[2,-3],[-4,5]],dtype=np.int64)
        self.assertEqual(weighted_linear(w,[7,-11],4,[2**70,9]),[2*2**70+36+28,3*2**70+45+44])
    def test_static_width_and_epsilon(self):
        self.assertEqual(EPSILON,round(768*1e-5*2**24))
        self.assertEqual(SCALE_NUMERATOR,math.isqrt(768<<48))
        self.assertEqual([(767*2**(2*b-2)+EPSILON).bit_length() for b in [21,22,23,24,25]],[50,52,54,56,58])
if __name__=='__main__':unittest.main()
