import math,unittest
import numpy as np
from no_inverse import zero_rms,EPSILON,SCALE_NUMERATOR,integer_heads

class ComputeTests(unittest.TestCase):
    def test_zero_and_channel_zero_only(self):
        x=np.zeros((3,768),dtype=np.int64);x[:,0]=[-2**30,0,2**30]
        np.testing.assert_array_equal(zero_rms(x),np.zeros_like(x))
        np.testing.assert_array_equal(x[:,0],[-2**30,0,2**30])
    def test_exact_reference_and_floor(self):
        x=np.zeros((4,768),dtype=np.int64)
        x[:,1:5]=[[1,-1,2,-2],[4096,-4096,10,-10],[2**20-1,-2**20,3,-7],[2**24,-2**24,0,1]]
        expected=[]
        for row in x:
            z=list(map(int,row));z[0]=0
            b=SCALE_NUMERATOR//max(math.isqrt(sum(v*v for v in z)+EPSILON)+1,64)
            expected.append([v*b//4096 for v in z])
        np.testing.assert_array_equal(zero_rms(x),expected)
    def test_wide_reference_no_wrap(self):
        x=np.zeros((1,768),dtype=object);x[0,1]=2**70;x[0,2]=-2**70
        out=zero_rms(x);self.assertTrue(np.all(out==0))
    def test_head_same_embedding(self):
        rng=np.random.default_rng(3);e=rng.integers(-3,4,(7,768),dtype=np.int64)
        l=rng.integers(-5,6,(1,768),dtype=np.int64)
        p=dict(embedding=e,tied_transform=np.eye(768,dtype=np.int64)*4096,tied_bias=np.zeros(768,dtype=np.int64),
            fused_weight=e.T,fused_bias=np.zeros(7,dtype=np.int64))
        fused,tied,_=integer_heads(l,p);np.testing.assert_array_equal(fused,tied)
    def test_wrong_shape(self):
        with self.assertRaises(ValueError):zero_rms(np.zeros((2,1024),dtype=np.int64))
if __name__=='__main__':unittest.main()
