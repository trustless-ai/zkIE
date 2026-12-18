#!/usr/bin/env python3
"""Offline NumPy-versus-PyTorch float32 Exp comparison; not a fused native-model trace."""
import argparse
import hashlib
import json
import platform
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    if not a.samples.is_file() or a.output_dir.exists() or a.threads < 1:
        p.error("samples must exist, output must be new, threads must be positive")
    import numpy as np
    import torch
    torch.set_num_threads(a.threads)
    with np.load(a.samples, allow_pickle=False) as samples:
        x = samples["input_f32"].copy()
        coordinates = samples["coordinates"].copy()
        previous = samples["offline_reference_f32"].copy()
    if x.dtype != np.float32 or x.ndim != 1 or coordinates.shape != (len(x), 5) or previous.dtype != np.float32 or previous.shape != x.shape or not np.isfinite(x).all():
        raise ValueError("unexpected or nonfinite samples")
    numpy_out = np.exp(x, dtype=np.float32)
    torch_out = torch.exp(torch.from_numpy(x)).numpy()
    if not np.isfinite(numpy_out).all() or not np.isfinite(torch_out).all():
        raise ValueError("nonfinite output")
    match = numpy_out.view(np.uint32) == torch_out.view(np.uint32)
    previous_match = numpy_out.view(np.uint32) == previous.view(np.uint32)
    error = np.abs(numpy_out.astype(np.float64) - torch_out.astype(np.float64))
    misses = np.flatnonzero(~match)
    a.output_dir.mkdir(parents=True)
    failures = a.output_dir / "mismatches.npz"
    np.savez_compressed(failures, sample_index=misses, coordinates=coordinates[misses],
                        input_f32=x[misses], numpy_exp_f32=numpy_out[misses],
                        torch_exp_f32=torch_out[misses], absolute_error_f64=error[misses])
    previous_misses = np.flatnonzero(~previous_match)
    previous_failures = a.output_dir / "previous_numpy_mismatches.npz"
    np.savez_compressed(previous_failures, sample_index=previous_misses,
                        coordinates=coordinates[previous_misses], input_f32=x[previous_misses],
                        previous_numpy_exp_f32=previous[previous_misses],
                        current_numpy_exp_f32=numpy_out[previous_misses])
    by_case = []
    for case in np.unique(coordinates[:, 0]):
        mask = coordinates[:, 0] == case
        by_case.append({"case_index": int(case), "samples": int(mask.sum()), "bit_equal": int((match & mask).sum()),
                        "max_abs_error": float(error[mask].max()) if mask.any() else None})
    report = {
        "scope": "Offline f32 inputs reconstructed from stored attention scores; NumPy exp and CPU torch.exp are separate post-hoc implementations, neither is native fused-model Exp nor a proof.",
        "samples_sha256": sha256(a.samples), "samples": int(len(x)), "bit_equal": int(match.sum()),
        "bit_mismatch": int(len(misses)), "denominator": int(len(x)),
        "max_absolute_error": float(error.max()) if len(error) else None,
        "mean_absolute_error": float(error.mean()) if len(error) else None,
        "previous_numpy_reference_bit_equal": int(previous_match.sum()),
        "previous_numpy_reference_denominator": int(len(x)),
        "previous_numpy_mismatch_file_sha256": sha256(previous_failures),
        "by_case": by_case, "mismatch_file_sha256": sha256(failures),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__, "torch_device": "cpu", "torch_threads": torch.get_num_threads(), "platform": platform.platform()},
    }
    with (a.output_dir / "report.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"samples": int(len(x)), "bit_equal": int(match.sum()), "bit_mismatch": int(len(misses)), "max_absolute_error": report["max_absolute_error"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
