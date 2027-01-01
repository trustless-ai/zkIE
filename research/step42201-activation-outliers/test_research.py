import unittest
from shared import *
from fixtures import generate
class FakeTokenizer:
    vocab_size=50257
    def encode(self,s,add_special_tokens=False):return [int.from_bytes(hashlib.sha256(word.encode()).digest()[:4],'little')%50257 for word in s.split()]
class Tests(unittest.TestCase):
    def test_fixture_count_unique_and_pairs(self):
        a=generate(FakeTokenizer());b=generate(FakeTokenizer());self.assertEqual(a,b)
        base=[x for x in a if x['kind']=='base'];self.assertEqual(len(base),300);self.assertEqual(len({tuple(x['tokens']) for x in base}),300)
        self.assertEqual(len(a),372)
        for j in range(12):
            rows={x['role']:x['tokens'] for x in a if x.get('pair')==j}
            self.assertEqual(rows['anchor'][1:],rows['replace_first'][1:]);self.assertEqual(rows['anchor'][0],rows['replace_suffix'][0])
            self.assertEqual(rows['anchor'],rows['extend_prefix'][:64])
            self.assertEqual(rows['anchor'][0],rows['swap_first_position31'][31])
    def test_exact_contributions_and_cancellation(self):
        x=contribution([2,-3,4],[5,6,2],7,7,True)
        self.assertEqual(x['net'],0);self.assertEqual(x['sum_abs'],36);self.assertEqual(x['cancellation'],1)
        self.assertIsNone(x['top']['1']['signed_over_net'])
    def test_incorrect_reconstruction_rejected(self):
        with self.assertRaises(AssertionError):contribution([2],[3],1,8,True)
    def test_fp_accumulation_bound(self):
        a=np.array([1.2,-3.4,5.6],dtype=np.float32);w=np.array([7.8,9.1,-2.3],dtype=np.float32);b=np.float32(.1)
        r=contribution(a,w,b,np.dot(a,w)+b);self.assertLessEqual(r['reconstruction_error'],r['fp32_bound'])
    def test_native_rotation_roundtrip(self):
        x=np.random.default_rng(42201).normal(size=(7,768))
        np.testing.assert_allclose(rotation.rotate(rotation.rotate(x),True),x,atol=2e-15,rtol=2e-15)
        np.testing.assert_allclose(rotation.Q3.T@rotation.Q3,np.eye(3),atol=5e-16)
    def test_centered_error_removes_only_common_shift(self):
        x=np.array([1.,2.,-3.,4.]);r=metrics.summary(x+5,x)
        self.assertEqual(r['mae'],5);self.assertEqual(r['centered_rmse'],0)
        self.assertLess(r['probability_max'],1e-15)
    def test_width_boundaries(self):
        self.assertEqual(c.bits(-16,15),5);self.assertEqual(c.bits(-17,15),6)
        self.assertEqual(c.bits(-16,16),6)
    def test_wide_reference_and_signed_ties(self):
        x=np.array([[2**60,-2**60]],dtype=np.int64);w=np.array([[2**20],[2**20-1]],dtype=np.int64)
        self.assertEqual(int(c.matmul(x,w)[0,0]),2**60)
        np.testing.assert_array_equal(c.rescale(np.array([-3,-1,1,3]),1),[-1,0,1,2])
if __name__=='__main__':unittest.main()
