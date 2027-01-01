"""Offline real-arithmetic identities; no production or proof imports."""
import importlib.util
import math
from fractions import Fraction
from pathlib import Path
import unittest

import numpy as np


_path = Path(__file__).resolve().parents[1] / 'step4219-numeric' / 'rotation.py'
_spec = importlib.util.spec_from_file_location('prior_numeric_rotation', _path)
rotation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rotation)
N = 768


class RotatedMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = rotation.rotate(np.eye(N))
        cls.rng = np.random.default_rng(4220)

    def assert_scaled_close(self, actual, expected):
        # Double precision implementation check, not an interval proof. A
        # generous O(N epsilon) allowance covers the dense test reductions.
        scale = max(1.0, float(np.max(np.abs(expected))))
        np.testing.assert_allclose(actual, expected, rtol=2e-12,
                                   atol=2e-12 * scale)

    def test_native_dimension_orthogonality_and_direction(self):
        self.assertEqual(self.r.shape, (N, N))
        self.assert_scaled_close(self.r.T @ self.r, np.eye(N))
        self.assert_scaled_close(self.r[:, 0], np.full(N, 1 / math.sqrt(N)))
        x = self.rng.normal(size=(3, N))
        self.assert_scaled_close(rotation.rotate(x), x @ self.r)
        self.assert_scaled_close(rotation.rotate(rotation.rotate(x), True), x)

    def test_centering_and_variance_use_768(self):
        x = self.rng.normal(size=(3, N)) + np.arange(3)[:, None] * 13
        u = rotation.rotate(x)
        self.assert_scaled_close(u[:, 0], math.sqrt(N) * x.mean(axis=-1))
        z = u.copy()
        z[:, 0] = 0
        centered = x - x.mean(axis=-1, keepdims=True)
        self.assert_scaled_close(z, rotation.rotate(centered))
        self.assert_scaled_close(np.sum(z * z, axis=-1) / N,
                                 np.mean(centered * centered, axis=-1))
        self.assertGreater(float(np.max(np.abs(np.sum(z*z, axis=-1) / (N-1)
                                              - np.mean(centered*centered, axis=-1)))),
                           1e-6)

    def test_fused_linear_and_residual_basis(self):
        x = self.rng.normal(size=(2, N))
        gamma = self.rng.normal(size=N)
        beta = self.rng.normal(size=N)
        w = self.rng.normal(size=(N, 11))
        b = self.rng.normal(size=11)
        centered = x - x.mean(axis=-1, keepdims=True)
        denominator = np.sqrt(np.mean(centered**2, axis=-1, keepdims=True) + 1e-5)
        normalized = centered / denominator
        u = rotation.rotate(x)
        z = u.copy()
        z[:, 0] = 0
        l = z / np.sqrt(np.sum(z*z, axis=-1, keepdims=True) / N + 1e-5)
        fused = self.r.T @ (gamma[:, None] * w)
        self.assert_scaled_close(l @ fused + beta @ w + b,
                                 (normalized * gamma + beta) @ w + b)
        branch = self.rng.normal(size=x.shape)
        self.assert_scaled_close(rotation.rotate(x + branch),
                                 rotation.rotate(x) + rotation.rotate(branch))

    def test_shared_embedding_head_requires_affine(self):
        l = self.rng.normal(size=(2, N))
        l[:, 0] = 0
        gamma = self.rng.normal(size=N)
        beta = self.rng.normal(size=N)
        e = self.rng.normal(size=(17, N))
        er = rotation.rotate(e)
        a = self.r.T @ (gamma[:, None] * self.r)
        c = rotation.rotate(beta)
        fused = self.r.T @ (gamma[:, None] * e.T)
        expected = l @ fused + beta @ e.T
        self.assert_scaled_close((l @ a + c) @ er.T, expected)
        self.assertGreater(float(np.max(np.abs(l @ er.T - expected))), 1)

    def test_scheme_a_constants_and_zero_guard(self):
        exact_e = Fraction(N, 100000) * (1 << 24)
        self.assertEqual(round(exact_e), 128849)
        target = math.isqrt(N << 48)
        self.assertEqual(target, 464943848)
        d_min = max(math.isqrt(128849) + 1, 64)
        self.assertEqual(d_min, 359)
        self.assertEqual(target // d_min, 1295108)
        self.assertEqual((target // d_min).bit_length(), 21)
        self.assertEqual((target + 4095) // 4096, 113512)

    def test_signed_translation_ties_and_neighbors(self):
        for shift in (1, 14, 39):
            a = 1 << shift
            h = a // 2
            for q in (-5, -2, -1, 0, 1, 2, 5):
                for r in (0, h-1, h, h+1, a-1):
                    p = q*a + r
                    for skip in (-(1 << 24), -1, 0, 1, (1 << 24)-1):
                        self.assertEqual(rotation.half_offset(skip*a + p, shift),
                                         skip + rotation.half_offset(p, shift))

    def test_logits_common_shift_metrics(self):
        logits = self.rng.normal(size=101)
        shifted = logits + 0.6
        softmax = lambda v: np.exp(v-v.max()) / np.exp(v-v.max()).sum()
        self.assert_scaled_close(softmax(logits), softmax(shifted))
        error = shifted-logits
        self.assertGreater(float(np.mean(np.abs(error))), 0.59)
        self.assertLess(float(np.sqrt(np.mean((error-error.mean())**2))), 1e-14)


if __name__ == '__main__':
    unittest.main()
