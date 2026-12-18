#!/usr/bin/env python3
"""Describe captured scores and probabilities; does not prove a relation."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-dir", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--fractional-bits", type=int, nargs="+", default=[8, 12, 16])
    parser.add_argument("--table-min", type=float, default=-16.0)
    parser.add_argument("--table-max", type=float, default=0.0)
    args = parser.parse_args()
    if not args.capture_dir.is_dir() or args.output_json.exists():
        parser.error("capture directory must exist and output must not")
    if args.capture_dir.resolve() in args.output_json.resolve().parents:
        parser.error("output must be outside the capture directory")
    if not 1 <= len(args.fractional_bits) <= 8 or any(not 0 <= n <= 30 for n in args.fractional_bits):
        parser.error("choose 1..8 fractional-bit values in [0,30]")
    if not args.table_min < args.table_max:
        parser.error("invalid candidate table domain")

    import numpy as np

    manifest_path = args.capture_dir / "manifest.json"
    tensor_path = args.capture_dir / "attention.npz"
    manifest = json.loads(manifest_path.read_text())
    count = manifest["token_count"]
    if not 2 <= count <= 128 or len(manifest["layers"]) != 12:
        raise ValueError("unexpected capture metadata")
    valid = np.tril(np.ones((count, count), dtype=bool))
    row_slices = []
    probability_slices = []
    row_maxima = []
    with np.load(tensor_path, allow_pickle=False) as archive:
        for layer in range(12):
            scores = archive[f"layer_{layer:02d}_scores"]
            probabilities = archive[f"layer_{layer:02d}_probabilities"]
            if scores.shape != (1, 12, count, count) or probabilities.shape != scores.shape:
                raise ValueError("unexpected tensor shape")
            if scores.dtype != np.float32 or probabilities.dtype != np.float32:
                raise ValueError("unexpected capture dtype")
            for head in range(12):
                for row in range(count):
                    row_scores = scores[0, head, row, :row + 1].astype(np.float64)
                    row_probs = probabilities[0, head, row, :row + 1].astype(np.float64)
                    if not np.isfinite(row_scores).all() or not np.isfinite(row_probs).all():
                        raise ValueError("nonfinite valid observation")
                    # Post-hoc analysis: not the native model's Max/Sub trace.
                    maximum = float(row_scores.max())
                    row_maxima.append(maximum)
                    row_slices.append(row_scores - maximum)
                    probability_slices.append(row_probs)
    differences = np.concatenate(row_slices)
    probabilities = np.concatenate(probability_slices)
    quantiles = [0.0, 0.01, 0.5, 0.99, 1.0]

    def summary(values):
        return {"count": int(values.size), "min": float(values.min()),
                "max": float(values.max()),
                "quantiles": {str(q): float(np.quantile(values, q)) for q in quantiles}}

    def quantization(values, bits):
        scale = 1 << bits
        rounded = np.rint(values * scale)
        restored = rounded / scale
        errors = np.abs(restored - values)
        return {"fractional_bits": bits, "scale": scale,
                "rounding": "nearest ties-to-even (numpy.rint); experimental only",
                "exact_count": int(np.count_nonzero(errors == 0)),
                "max_absolute_error": float(errors.max()),
                "mean_absolute_error": float(errors.mean()),
                "squared_error_mean": float(np.mean(errors * errors))}

    out_of_domain = (differences < args.table_min) | (differences > args.table_max)
    report = {
        "scope": "Descriptive statistics only; not a proof or a production rounding policy.",
        "difference_source": "Post-hoc float64 subtraction from captured float32 scores and row maxima; not captured native Max/Sub operations.",
        "probability_source": "Actual captured native Softmax outputs; no Exp values are reconstructed or claimed captured.",
        "table_domain": {"min": args.table_min, "max": args.table_max,
                         "status": "analysis candidate, not an approved table",
                         "out_of_domain_count": int(np.count_nonzero(out_of_domain)),
                         "out_of_domain_fraction": float(np.mean(out_of_domain))},
        "provenance": {"capture_manifest_sha256": digest(manifest_path),
                       "capture_npz_sha256": digest(tensor_path),
                       "model": manifest.get("model"), "revision": manifest.get("revision"),
                       "weights_sha256": manifest.get("weights_sha256"),
                       "token_sha256": manifest.get("token_sha256"),
                       "token_count": count},
        "row_maxima": summary(np.asarray(row_maxima)),
        "max_sub_differences": summary(differences),
        "native_probabilities": summary(probabilities),
        "difference_quantization": [quantization(differences, n) for n in args.fractional_bits],
        "probability_quantization": [quantization(probabilities, n) for n in args.fractional_bits],
    }
    with args.output_json.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
