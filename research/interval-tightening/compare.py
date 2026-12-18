#!/usr/bin/env python3
"""Compare sampled tight Exp intervals with the earlier checkpoint.

NumPy Exp is an offline reconstruction, not native Hint or a correctly rounded
oracle. Epsilon denotes a conditional assumption, not a proved kernel bound.
"""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from bounds import tight_interval

SEEDS = (173, 2026, 65537)
EPSILONS = (("zero", Fraction(0)), ("2m24", Fraction(1, 1 << 24)))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def describe(low, high, y, sy):
    width = high - low
    ok = (low <= y) & (y <= high)
    deviation = np.maximum(np.abs(low - y), np.abs(high - y))
    keys, counts = np.unique(width, return_counts=True)
    return {"matches": int(ok.sum()), "failures": int((~ok).sum()),
            "unique_output": int((width == 0).sum()),
            "width_min": int(width.min()), "width_max": int(width.max()),
            "width_mean": float(width.mean()),
            "width_histogram": [[int(k), int(c)] for k, c in zip(keys, counts)],
            "max_endpoint_deviation_from_saved_y_units": int(deviation.max()),
            "max_endpoint_deviation_from_saved_y_real": float(deviation.max()) / sy}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    source = args.input_dir.resolve(strict=True)
    out = args.output_dir.resolve()
    if out == source or source in out.parents or out in source.parents:
        raise ValueError("Input and output directories must be disjoint")
    original = json.loads((source / "report.json").read_text())
    expected_raw = {int(a["seed"]): a["raw_sha256"] for a in original["seeds"]}
    expected_tables = {(int(a["input_bits"]), int(a["output_bits"])): a["sha256"] for a in original["tables"]}
    sources = {"report.json": sha(source / "report.json")}
    raw = {}
    for seed in SEEDS:
        path = source / f"seed-{seed}-raw.npz"
        digest = sha(path)
        if digest != expected_raw[seed]:
            raise ValueError(f"raw SHA-256 mismatch: {path}")
        sources[path.name] = digest
        with np.load(path, allow_pickle=False) as data:
            raw[seed] = (data["input_f32"].copy(), data["offline_numpy_exp_f32"].copy(), data["coordinates"].copy())
        x, y, coords = raw[seed]
        if x.dtype != np.float32 or y.dtype != np.float32 or x.ndim != 1 or y.shape != x.shape or len(coords) != len(x):
            raise ValueError(f"invalid raw arrays: {path}")
        if not np.isfinite(x).all() or not np.isfinite(y).all() or not ((-192 <= x) & (x <= 0)).all():
            raise ValueError(f"invalid input domain or non-finite value: {path}")
    out.mkdir(parents=False, exist_ok=False)
    results = {"scope": "Offline reconstructed NumPy float32 Exp; not native Hint or correctly rounded oracle. Conditional epsilon is not a proved kernel bound.", "domain": [-192, 0], "rounding": "nearest ties to even", "source_sha256": sources, "cases": []}
    for b in (4, 8):
        sx = 1 << b
        quantized = {s: np.rint(raw[s][0].astype(np.float64) * sx).astype(np.int64) for s in SEEDS}
        keys = np.unique(np.concatenate([quantized[s] for s in SEEDS]))
        for ob in (8, 16, 24):
            sy = 1 << ob
            table_path = source / f"table-{b}-{ob}.bin"
            digest = sha(table_path)
            if digest != expected_tables[(b, ob)]:
                raise ValueError(f"table SHA-256 mismatch: {table_path}")
            sources[table_path.name] = digest
            table = np.fromfile(table_path, dtype="<i4").reshape(-1, 3)
            if not np.array_equal(table[:, 0], np.arange(-192 * sx, 1, dtype=np.int64)):
                raise ValueError(f"invalid old table keys: {table_path}")
            old_low = np.maximum(table[:, 1], 0).astype(np.int64)
            old_high = np.minimum(table[:, 2], sy).astype(np.int64)
            # Share each key across seeds; save both epsilon cases for width accounting.
            computed = {}
            for label, epsilon in EPSILONS:
                ranges = [tight_interval(int(q), sx, sy, -192, 0, epsilon)[:2] for q in keys]
                computed[label] = (np.maximum(np.array([a for a, _ in ranges], dtype=np.int64), 0),
                                   np.minimum(np.array([z for _, z in ranges], dtype=np.int64), sy))
            for label, epsilon in EPSILONS:
                tight_low, tight_high = computed[label]
                if np.any(tight_low > tight_high):
                    raise ValueError("empty output interval")
                for seed in SEEDS:
                    x, y, coords = raw[seed]
                    X = quantized[seed]
                    Y = np.rint(y.astype(np.float64) * sy).astype(np.int64)
                    src_case = source / f"seed-{seed}-{b}-{ob}.npz"
                    sources[src_case.name] = sha(src_case)
                    with np.load(src_case, allow_pickle=False) as prior:
                        if not np.array_equal(X, prior["X"]) or not np.array_equal(Y, prior["Y"]):
                            raise ValueError(f"saved X/Y differ from raw input: {src_case}")
                    p = np.searchsorted(keys, X)
                    l, h = tight_low[p], tight_high[p]
                    oldp = X + 192 * sx
                    ol, oh = old_low[oldp], old_high[oldp]
                    zero_l, zero_h = computed["zero"][0][p], computed["zero"][1][p]
                    eps_l, eps_h = computed["2m24"][0][p], computed["2m24"][1][p]
                    # Fixed 8/8 single-point baseline and common float64 Exp reference.
                    # Both are numerical proxies; neither is a certified extremum.
                    reference = np.exp(x.astype(np.float64))
                    base_x = np.rint(x.astype(np.float64) * 256.0) / 256.0
                    base_y = np.rint(np.exp(base_x) * 256.0) / 256.0
                    baseline_error = np.abs(base_y - reference)
                    hint_error = np.maximum(np.abs(l.astype(np.float64) / sy - reference),
                                            np.abs(h.astype(np.float64) / sy - reference))
                    base_arg, hint_arg = int(np.argmax(baseline_error)), int(np.argmax(hint_error))
                    ok = (l <= Y) & (Y <= h)
                    old_ok = (ol <= Y) & (Y <= oh)
                    alternative = np.where(Y != l, l, h)
                    has_alternative = ok & (alternative != Y)
                    dest = out / f"seed-{seed}-{b}-{ob}-eps-{label}.npz"
                    np.savez_compressed(dest, sample_index=np.arange(len(x), dtype=np.int64), X=X, Y=Y,
                        old_lower=ol, old_upper=oh, tight_lower=l, tight_upper=h, old_ok=old_ok,
                        tight_ok=ok, failed_indices=np.flatnonzero(~ok), alternative=alternative,
                        has_alternative=has_alternative, baseline_error_f64=baseline_error,
                        hint_endpoint_error_f64=hint_error)
                    results["cases"].append({"seed": seed, "input_bits": b, "output_bits": ob,
                        "epsilon": label, "count": len(x), "sampled_unique_keys_across_seeds": len(keys),
                        "old": describe(ol, oh, Y, sy), "tight": describe(l, h, Y, sy),
                        "tight_alternative_count": int(has_alternative.sum()),
                        "width_accounting": {
                            "zero_epsilon_bucket_width_mean": float(np.mean(zero_h - zero_l)),
                            "conditional_kernel_expansion_mean": float(np.mean((eps_h - eps_l) - (zero_h - zero_l))),
                            "old_artificial_expansion_vs_conditional_mean": float(np.mean((oh - ol) - (eps_h - eps_l))),
                            "zero_epsilon_bucket_width_max": int(np.max(zero_h - zero_l)),
                            "conditional_kernel_expansion_max": int(np.max((eps_h - eps_l) - (zero_h - zero_l))),
                            "old_artificial_expansion_vs_conditional_max": int(np.max((oh - ol) - (eps_h - eps_l)))},
                        "sample_error_proxy": {
                            "scope": "NumPy float64 exp approximation, not certified or native; baseline fixed at 8 input and 8 output bits; common original x and absolute scale",
                            "baseline_max": float(baseline_error[base_arg]), "baseline_argmax_index": base_arg,
                            "baseline_argmax_coordinates": coords[base_arg].tolist(),
                            "hint_max": float(hint_error[hint_arg]), "hint_argmax_index": hint_arg,
                            "hint_argmax_coordinates": coords[hint_arg].tolist(),
                            "difference_of_sample_maxima": float(hint_error[hint_arg] - baseline_error[base_arg])},
                        "artifact": dest.name, "artifact_sha256": sha(dest)})
                    # Preserve completed cases even if a later case times out.
                    (out / "report.partial.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "report.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "report.partial.json").unlink()
    manifest = {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
