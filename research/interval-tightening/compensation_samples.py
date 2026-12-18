#!/usr/bin/env python3
"""Sample comparison of tight Exp buckets against a fixed 8/8 baseline.

NumPy float64 exp is an uncertified numerical proxy, not a correctly rounded
oracle or native-kernel evidence. Sample maxima do not prove global extrema.
This script does not modify the first checkpoint artifacts.
"""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from bounds import tight_interval

SEEDS = (173, 2026, 65537)
CONFIGS = ((9, 8), (8, 9), (9, 9), (10, 8))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path,
                        help="First checkpoint probe directory with report and raw NPZ files")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="Fresh directory, disjoint from input directory")
    args = parser.parse_args()
    source = args.input_dir.resolve(strict=True)
    out = args.output_dir.resolve()
    if out == source or source in out.parents or out in source.parents:
        raise ValueError("Input and output directories must be disjoint")
    source_report = source / "report.json"
    previous = json.loads(source_report.read_text())
    expected = {int(row["seed"]): row["raw_sha256"] for row in previous["seeds"]}
    sources = {source_report.name: sha(source_report)}
    samples = {}
    for seed in SEEDS:
        path = source / f"seed-{seed}-raw.npz"
        sources[path.name] = sha(path)
        if sources[path.name] != expected[seed]:
            raise ValueError(f"Raw input SHA-256 mismatch: {path}")
        with np.load(path, allow_pickle=False) as data:
            x = data["input_f32"].copy()
            coords = data["coordinates"].copy()
        if x.dtype != np.float32 or x.ndim != 1 or len(coords) != len(x):
            raise ValueError(f"Invalid arrays in {path}")
        if not np.isfinite(x).all() or not ((-192 <= x) & (x <= 0)).all():
            raise ValueError(f"Input outside declared domain: {path}")
        xd = x.astype(np.float64)
        reference = np.exp(xd)
        baseline_x = np.rint(xd * 256.0) / 256.0
        baseline_int = np.rint(np.exp(baseline_x) * 256.0).astype(np.int64)
        baseline_error = np.abs(baseline_int.astype(np.float64) / 256.0 - reference)
        samples[seed] = (xd, coords, reference, baseline_int, baseline_error)
    out.mkdir(parents=False, exist_ok=False)
    report = {"scope": "Scalar Exp; offline reconstructed inputs; NumPy float64 exp approximations, not certified or native. Sample maxima are not global worst cases.",
              "domain": [-192, 0], "epsilon": "0", "rounding": "nearest ties to even",
              "baseline": "fixed 8 input fractional bits, 8 output fractional bits; output RNE(256*exp(RNE(256*x)/256))/256 using NumPy float64 as proxy",
              "metric": "absolute error from common NumPy float64 exp(x); E_H is furthest tight interval endpoint; per-sample positive E_H - E_Q is an approximate pointwise counterexample, not a global worst-case counterexample",
              "source_sha256": sources, "cases": []}
    # The exact engine is called once for each union key, per (input, output) config.
    for b, ob in CONFIGS:
        sx, sy = 1 << b, 1 << ob
        xs = {seed: np.rint(samples[seed][0] * sx).astype(np.int64) for seed in SEEDS}
        keys = np.unique(np.concatenate([xs[seed] for seed in SEEDS]))
        intervals = [tight_interval(int(key), sx, sy, -192, 0, Fraction(0))[:2] for key in keys]
        key_l = np.array([a for a, _ in intervals], dtype=np.int64)
        key_h = np.array([b for _, b in intervals], dtype=np.int64)
        if np.any(key_l > key_h):
            raise ValueError("Empty interval for an observed key")
        key_path = out / f"keys-{b}-{ob}.npz"
        np.savez_compressed(key_path, X=keys, tight_lower=key_l, tight_upper=key_h)
        for seed in SEEDS:
            x, coords, reference, base_y, base_error = samples[seed]
            X = xs[seed]
            indices = np.searchsorted(keys, X)
            lower, upper = key_l[indices], key_h[indices]
            lower_error = np.abs(lower.astype(np.float64) / sy - reference)
            upper_error = np.abs(upper.astype(np.float64) / sy - reference)
            hint_error = np.maximum(lower_error, upper_error)
            difference = hint_error - base_error
            failures = np.flatnonzero(difference > 0)
            q_arg = int(np.argmax(base_error))
            h_arg = int(np.argmax(hint_error))
            diff_arg = int(np.argmax(difference))
            artifact = out / f"seed-{seed}-{b}-{ob}.npz"
            np.savez_compressed(artifact, sample_index=np.arange(len(x), dtype=np.int64),
                X=X, lower=lower, upper=upper, baseline_Y=base_y,
                reference_f64=reference, baseline_error_f64=base_error,
                hint_error_f64=hint_error, difference_f64=difference, pointwise_failure_indices=failures)
            report["cases"].append({"seed": seed, "input_bits": b, "output_bits": ob,
                "count": len(x), "union_key_count": len(keys), "key_artifact": key_path.name,
                "key_artifact_sha256": sha(key_path), "sample_baseline_max_proxy": float(base_error[q_arg]),
                "sample_baseline_argmax_index": q_arg, "sample_baseline_argmax_coordinates": coords[q_arg].tolist(),
                "sample_hint_max_proxy": float(hint_error[h_arg]), "sample_hint_argmax_index": h_arg,
                "sample_hint_argmax_coordinates": coords[h_arg].tolist(),
                "difference_of_sample_maxima_proxy": float(hint_error[h_arg] - base_error[q_arg]),
                "pointwise_failure_count_proxy": int(len(failures)),
                "max_pointwise_difference_proxy": float(difference[diff_arg]),
                "max_pointwise_difference_argmax_index": diff_arg,
                "max_pointwise_difference_argmax_coordinates": coords[diff_arg].tolist(),
                "artifact": artifact.name, "artifact_sha256": sha(artifact)})
            (out / "report.partial.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "report.partial.json").unlink()
    manifest = {path.name: sha(path) for path in sorted(out.iterdir()) if path.is_file()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
