#!/usr/bin/env python3
"""Reconcile old raw/cropped tables and tight intervals on the same samples.

No native Exp or cryptographic claim is made. The conditional epsilon interval
is clipped to [0, Sy], requiring the additional hypothesis h in [0, 1].
Run on the coordinated test machine only after compare.py finishes.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = (173, 2026, 65537)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def distribution(values):
    keys, counts = np.unique(values, return_counts=True)
    return {"min": int(values.min()), "max": int(values.max()),
            "mean": float(values.mean()),
            "histogram": [[int(k), int(v)] for k, v in zip(keys, counts)]}


def stats(low, high, y, scale):
    ok = (low <= y) & (y <= high)
    delta = np.maximum(np.abs(low - y), np.abs(high - y))
    return {"matches": int(ok.sum()), "failures": int((~ok).sum()),
            "unique_outputs": int((low == high).sum()),
            "width": distribution(high - low),
            "max_endpoint_deviation_from_saved_y_units": int(delta.max()),
            "max_endpoint_deviation_from_saved_y_real": float(delta.max()) / scale}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="First checkpoint probe output")
    parser.add_argument("--comparison-dir", type=Path, required=True, help="Completed compare.py output")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh independent output directory")
    args = parser.parse_args()
    source = args.input_dir.resolve(strict=True)
    comparison = args.comparison_dir.resolve(strict=True)
    out = args.output_dir.resolve()
    for path in (source, comparison):
        if out == path or out in path.parents or path in out.parents:
            raise ValueError("Output must be disjoint from both inputs")
    original = json.loads((source / "report.json").read_text())
    comparison_report = json.loads((comparison / "report.json").read_text())
    manifest = json.loads((comparison / "manifest.json").read_text())
    if len(comparison_report["cases"]) != 36:
        raise ValueError("comparison report is incomplete")
    for name, expected in manifest.items():
        if Path(name).name != name or sha(comparison / name) != expected:
            raise ValueError(f"comparison manifest mismatch: {name}")
    old_hashes = {(int(t["input_bits"]), int(t["output_bits"])): t["sha256"] for t in original["tables"]}
    sources = {"old_report_sha256": sha(source / "report.json"),
               "comparison_manifest_sha256": sha(comparison / "manifest.json"),
               "comparison_report_sha256": sha(comparison / "report.json"), "old_tables": {}}
    out.mkdir(parents=False, exist_ok=False)
    report = {"scope": "Offline reconstructed NumPy Exp; no native kernel, correct-rounding or proof claim.",
              "assumptions": "Conditional epsilon 2^-24 and additional h in [0,1]; all interval widths in integer output units. Zero-epsilon width is compared with the 2^-24 conditional tight width. The old raw table itself was an uncertified numerical candidate.",
              "source_sha256": sources, "cases": []}
    for b in (4, 8):
        sx = 1 << b
        for ob in (8, 16, 24):
            sy = 1 << ob
            table_path = source / f"table-{b}-{ob}.bin"
            digest = sha(table_path)
            if digest != old_hashes[(b, ob)]:
                raise ValueError(f"old table hash mismatch: {table_path}")
            sources["old_tables"][table_path.name] = digest
            table = np.fromfile(table_path, dtype="<i4").reshape(-1, 3)
            if not np.array_equal(table[:, 0], np.arange(-192 * sx, 1, dtype=np.int64)):
                raise ValueError(f"old table keys invalid: {table_path}")
            for seed in SEEDS:
                data = []
                for label in ("zero", "2m24"):
                    name = f"seed-{seed}-{b}-{ob}-eps-{label}.npz"
                    if name not in manifest:
                        raise ValueError(f"missing comparison artifact: {name}")
                    with np.load(comparison / name, allow_pickle=False) as z:
                        data.append({key: z[key].copy() for key in ("sample_index", "X", "Y", "old_lower", "old_upper", "tight_lower", "tight_upper")})
                zero, eps = data
                for key in ("sample_index", "X", "Y", "old_lower", "old_upper"):
                    if not np.array_equal(zero[key], eps[key]):
                        raise ValueError(f"case identity mismatch: {seed}/{b}/{ob}/{key}")
                X, Y = zero["X"], zero["Y"]
                if np.any(X < -192 * sx) or np.any(X > 0):
                    raise ValueError("out-of-domain table key")
                p = X + 192 * sx
                raw_l, raw_h = table[p, 1].astype(np.int64), table[p, 2].astype(np.int64)
                cut_l, cut_h = np.maximum(raw_l, 0), np.minimum(raw_h, sy)
                if not np.array_equal(cut_l, eps["old_lower"]) or not np.array_equal(cut_h, eps["old_upper"]):
                    raise ValueError("comparison cropped table differs from original table")
                z_l, z_h = zero["tight_lower"], zero["tight_upper"]
                e_l, e_h = eps["tight_lower"], eps["tight_upper"]
                bad_zero = np.flatnonzero((z_l < e_l) | (z_h > e_h))
                bad_old = np.flatnonzero((e_l < cut_l) | (e_h > cut_h))
                name = f"seed-{seed}-{b}-{ob}.npz"
                artifact = out / name
                np.savez_compressed(artifact, sample_index=zero["sample_index"], X=X, Y=Y,
                    old_raw_lower=raw_l, old_raw_upper=raw_h, old_clipped_lower=cut_l, old_clipped_upper=cut_h,
                    zero_lower=z_l, zero_upper=z_h, conditional_lower=e_l, conditional_upper=e_h,
                    zero_not_in_conditional_indices=bad_zero, conditional_not_in_old_clipped_indices=bad_old,
                    old_raw_failed_indices=np.flatnonzero((Y < raw_l) | (Y > raw_h)),
                    old_clipped_failed_indices=np.flatnonzero((Y < cut_l) | (Y > cut_h)),
                    conditional_failed_indices=np.flatnonzero((Y < e_l) | (Y > e_h)))
                account = {"zero_epsilon_width": distribution(z_h - z_l)}
                if len(bad_zero) == 0:
                    account["conditional_kernel_expansion"] = distribution((e_h - e_l) - (z_h - z_l))
                else:
                    account["conditional_kernel_expansion"] = None
                if len(bad_old) == 0:
                    account["old_clipped_artificial_expansion_vs_conditional"] = distribution((cut_h - cut_l) - (e_h - e_l))
                else:
                    account["old_clipped_artificial_expansion_vs_conditional"] = None
                report["cases"].append({"seed": seed, "input_bits": b, "output_bits": ob, "count": len(X),
                    "old_raw": stats(raw_l, raw_h, Y, sy), "old_clipped": stats(cut_l, cut_h, Y, sy),
                    "tight_conditional": stats(e_l, e_h, Y, sy), "width_accounting": account,
                    "zero_not_in_conditional_count": len(bad_zero), "conditional_not_in_old_clipped_count": len(bad_old),
                    "artifact": name, "artifact_sha256": sha(artifact)})
                (out / "report.partial.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "report.partial.json").unlink()
    (out / "manifest.json").write_text(json.dumps({p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}, indent=2) + "\n")


if __name__ == "__main__":
    main()
