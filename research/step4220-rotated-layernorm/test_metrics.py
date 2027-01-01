import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from metrics import errors, summary
from historical_compare import compare


class MetricsTests(unittest.TestCase):
    def test_common_offset_preserves_probabilities_not_raw_error(self):
        r = np.array([-3., 0., 1., 5.])
        m = summary(r+1000., r)
        self.assertEqual(m['mae'], 1000.)
        self.assertEqual(m['centered_rmse'], 0.)
        self.assertEqual(m['probability_l1'], 0.)
        self.assertEqual(m['probability_kl_reference_candidate_nats'], 0.)
        self.assertTrue(m['top1_agrees'])

    def test_center_direct(self):
        m = errors(np.array([100000001., 99999999.]))
        self.assertEqual(m['centered_rmse'], 1.)
        self.assertEqual(m['signed_mean'], 100000000.)

    def test_large_logit_range_kl_no_log_zero(self):
        m = summary(np.array([-1000., 1000.]), np.array([1000., -1000.]), topk=(1, 2))
        self.assertEqual(m['probability_tv'], 1.)
        self.assertEqual(m['probability_kl_reference_candidate_nats'], 2000.)
        self.assertFalse(m['top1_agrees'])
        self.assertEqual(m['topk_overlap']['1'], 0.)

    def test_stable_tie_ranking(self):
        m = summary([1., 1., 0.], [1., 1., 0.], topk=(1, 5))
        self.assertEqual(m['top1_candidate'], 0)
        self.assertEqual(m['topk_overlap']['5'], 1.)

    def test_reject_invalid(self):
        for c, r in [([], []), ([1.], [1., 2.]), ([float('nan')], [1.]), ([[1.]], [[1.]])]:
            with self.assertRaises(ValueError):
                summary(c, r)

    def test_saved_artifacts_and_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); c = root/'old'/'case'; i = root/'inverse'/'case'
            c.mkdir(parents=True); i.mkdir(parents=True)
            np.save(c/'logits-fp32.npy', np.array([0., 1., 2.], dtype=np.float32))
            np.save(c/'logits-q24.npy', np.array([0, 1, 2], dtype=np.int64)*(1 << 24))
            np.save(i/'logits-q24.npy', np.array([1, 2, 3], dtype=np.int64)*(1 << 24))
            np.save(c/'tokens.npy', np.array([1, 2]))
            rows = compare(c.parent, i.parent, root/'out')
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['mae'], 0.)
            self.assertEqual(rows[1]['mae'], 1.)
            self.assertAlmostEqual(rows[1]['probability_l1'], 0.)
            pins = json.loads((root/'out'/'historical-pins.json').read_text())
            self.assertFalse(pins['inference_rerun'])
            (c/'summary.json').write_text(json.dumps({'files': {'logits-q24.npy': 'bad'}}))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                compare(c.parent, i.parent, root/'out2')


if __name__ == '__main__':
    unittest.main()
