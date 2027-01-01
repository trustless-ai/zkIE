import sys,unittest,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.dataset import token_sha,load_cases
from common.precision import select_port,derived
from common.observation import DetailedObserver
from prepare import extend,generate
class Tokenizer:
    def encode(self,s,**kw):return list(s.encode())
class Tests(unittest.TestCase):
    def test_dataset_partition(self):
        old=[dict(name='old',tokens=[1,2],split='old_holdout',group='old')]
        a=extend(old,Tokenizer());b=extend(old,Tokenizer());self.assertEqual(a,b);self.assertEqual(a[:1],old)
        self.assertEqual(len(a),49);self.assertEqual(len({token_sha(v['tokens']) for v in a}),49)
        self.assertEqual(sum(v['split']=='calibration' for v in a),24)
        for split in ('calibration','new_holdout'):
            rows=[v for v in a if v['split']==split];self.assertEqual({len(v['tokens']) for v in rows},{512,1024});self.assertEqual(len({v['group'] for v in rows}),6)
    def test_complete_violation_locations(self):
        o=DetailedObserver();x=np.zeros((12,3,64),dtype=np.int64);x[0,:,0]=[-(1<<28),(1<<28)-1,1<<28];x[1,0,1]=-(1<<28)-1
        o('q',x,24);self.assertEqual(len(o.violations),2);self.assertEqual(o.rows[-1]['outside_channels'],2)
    def test_mode_precision_propagation(self):
        d=derived([23,22,21],15);self.assertEqual((d['score'],d['softmax_shift'],d['context'],d['projection'],d['residual_shift']),(48,34,36,48,36))
    def test_calibration_only_and_margin(self):
        x=[np.array([[4096,-4096]],dtype=np.int64)];w=np.array([[1.,0.],[0.,1.]]);b=np.zeros(2)
        _,_,a=select_port(x,w,b,29);self.assertEqual(a['fraction_bits'],24)
        self.assertLessEqual(max(abs(a['calibration_min']),abs(a['calibration_max'])),a['margin_limit'])
    def test_rescale_existing_checks(self):
        from common.capacity import rescale_admission,interval_rescale
        x=rescale_admission(-(1<<60),1<<60,39)
        self.assertFalse(x['guard61']);self.assertTrue(x['core_range_width']);self.assertTrue(x['centered_difference'])
        for shift in (14,35,39):
            d=1<<shift
            for q in (-100,-2,-1,0,1,100):
                for r in (-1,0,1):
                    n=q*d+d//2+r
                    lo,hi=interval_rescale(n,n,shift);self.assertEqual(lo,hi);self.assertEqual(lo,q+(r>=0))
    def test_directional_normalization_bound(self):
        from common.capacity import normalization_column_intervals
        from common.rotated import zero_rms
        rng=np.random.default_rng(42206);w=rng.integers(-8,9,(768,5));b=rng.integers(-100,100,5)
        lo,hi=normalization_column_intervals(w,b)
        for scale in (0,1,4096,1<<21):
            x=rng.integers(-scale,scale+1,(8,768));y=zero_rms(x)@w+b
            self.assertTrue(np.all(y>=lo));self.assertTrue(np.all(y<=hi))
    def test_signed22_normalizer_capacity(self):
        from common.capacity import normalizer_input_capacity
        r=normalizer_input_capacity(1<<21);self.assertTrue(r['radicand_centered']);self.assertTrue(r['reciprocal_positive_sufficient'])
if __name__=='__main__':unittest.main()
