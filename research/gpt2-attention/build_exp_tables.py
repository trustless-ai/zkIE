#!/usr/bin/env python3
"""Actual offline table construction, not a native Exp capture or proof."""
import argparse, hashlib, json, os, platform, resource, time
from pathlib import Path

def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=["grid", "sparse-f32", "full-f32"], required=True)
    p.add_argument("--min", type=float, default=-192.)
    p.add_argument("--max", type=float, default=0.)
    p.add_argument("--fraction-bits", type=int, default=4)
    p.add_argument("--seed", type=int, default=173)
    p.add_argument("--sample-per-case", type=int, default=50000)
    p.add_argument("--max-entries", type=int, required=True)
    a = p.parse_args()
    if not -1024 <= a.min < a.max <= 0 or not 0 <= a.fraction_bits <= 24 or a.sample_per_case < 1 or a.max_entries < 1:
        p.error("invalid bounds or limit")
    if a.output_dir.exists() or not a.capture_root.is_dir() or a.capture_root.resolve() in a.output_dir.resolve().parents:
        p.error("output must be new and outside capture root")
    import numpy as np
    lo, hi = np.float32(a.min), np.float32(a.max)
    if float(lo) != a.min or float(hi) != a.max:
        p.error("endpoints must be exactly float32")
    index_path = a.capture_root / "index.json"
    idx = json.loads(index_path.read_text())
    rng = np.random.default_rng(a.seed)
    xs, cs, sources = [], [], []
    for case in idx["cases"]:
        name = case["name"]
        if not name or "/" in name or name in (".", ".."):
            raise ValueError("invalid case name")
        path = a.capture_root / name / "attention.npz"
        if digest(path) != case["capture_npz_sha256"]:
            raise ValueError("capture digest mismatch: " + name)
        n = case["token_count"]
        rows, coords = [], []
        with np.load(path, allow_pickle=False) as z:
            for layer in range(12):
                scores = z[f"layer_{layer:02d}_scores"]
                if scores.dtype != np.float32 or scores.shape != (1, 12, n, n):
                    raise ValueError("unexpected source shape or dtype")
                for head in range(12):
                    for row in range(n):
                        v = scores[0, head, row, :row + 1]
                        if not np.isfinite(v).all():
                            raise ValueError("nonfinite source")
                        rows.append((v - v.max()).astype(np.float32))
                        coords.extend((layer, head, row, c) for c in range(row + 1))
        x = np.concatenate(rows)
        selection = rng.choice(len(x), size=min(a.sample_per_case, len(x)), replace=False)
        xs.append(x[selection])
        cs.append(np.column_stack((np.full(len(selection), len(sources), dtype=np.int32), np.asarray(coords, dtype=np.int32)[selection])))
        sources.append({"name": name, "capture_sha256": case["capture_npz_sha256"], "token_sha256": case["token_sha256"], "available": int(len(x)), "sampled": int(len(selection))})
    x = np.concatenate(xs)
    coords = np.concatenate(cs)
    reference = np.exp(x, dtype=np.float32)
    within = (x >= lo) & (x <= hi)
    start = time.monotonic()
    poszero = None
    if a.mode == "grid":
        scale = 1 << a.fraction_bits
        first, last = int(np.ceil(float(lo) * scale)), int(np.floor(float(hi) * scale))
        count = last - first + 1
        if count > a.max_entries or count <= 0:
            raise ValueError(f"grid entries {count} exceed cap {a.max_entries}")
        keys = (np.arange(first, last + 1, dtype=np.float64) / scale).astype(np.float32)
        vals = np.exp(keys, dtype=np.float32)
        slots = np.rint(x.astype(np.float64) * scale).astype(np.int64) - first
        safe = np.clip(slots, 0, count - 1)
        hit = within & (slots >= 0) & (slots < count) & (keys[safe].view(np.uint32) == x.view(np.uint32))
    elif a.mode == "sparse-f32":
        keys = np.unique(x[within].view(np.uint32))
        count = len(keys)
        if count > a.max_entries or count <= 0:
            raise ValueError(f"sparse entries {count} exceed cap or none")
        vals = np.exp(keys.view(np.float32), dtype=np.float32)
        slots = np.searchsorted(keys, x.view(np.uint32))
        safe = np.minimum(slots, count - 1)
        hit = within & (slots < count) & (keys[safe] == x.view(np.uint32))
    else:
        # Every negative value from hi to lo, including negative subnormals and -0.
        lowbits = int(hi.view(np.uint32)) & 0x7fffffff
        highbits = int(lo.view(np.uint32)) & 0x7fffffff
        count = highbits - lowbits + 1
        if count + int(hi == 0) > a.max_entries or count <= 0:
            raise ValueError(f"full interval entries {count + int(hi == 0)} exceed cap {a.max_entries}")
        keys = np.arange(lowbits, highbits + 1, dtype=np.uint32) | np.uint32(0x80000000)
        vals = np.exp(keys.view(np.float32), dtype=np.float32)
        raw = x.view(np.uint32)
        slots = (raw & np.uint32(0x7fffffff)).astype(np.int64) - lowbits
        safe = np.clip(slots, 0, count - 1)
        poszero = within & (raw == 0) & (hi == 0)
        hit = (within & (slots >= 0) & (slots < count) & (keys[safe] == raw)) | poszero
    seconds = time.monotonic() - start
    table_bytes = int(keys.nbytes + vals.nbytes)
    found = vals[safe].copy()
    if poszero is not None and hi == 0:
        found[poszero] = np.float32(1.)
        count += 1
        table_bytes += 8
    # Raw little-endian u32 files are directly accepted by exp_whir_commit.
    a.output_dir.mkdir(parents=True)
    t = time.monotonic()
    with (a.output_dir / "keys.u32le").open("xb") as f:
        (keys.view(np.uint32) if a.mode == "grid" else keys).astype("<u4", copy=False).tofile(f)
        if poszero is not None and hi == 0:
            f.write((0).to_bytes(4, "little"))
    with (a.output_dir / "values.u32le").open("xb") as f:
        vals.view(np.uint32).astype("<u4", copy=False).tofile(f)
        if poszero is not None and hi == 0:
            f.write((0x3f800000).to_bytes(4, "little"))
    disk_seconds = time.monotonic() - t
    disk_bytes = (a.output_dir / "keys.u32le").stat().st_size + (a.output_dir / "values.u32le").stat().st_size
    if disk_bytes != count * 8:
        raise ValueError("table file lengths do not equal two u32 values per entry")
    eq = found[hit].view(np.uint32) == reference[hit].view(np.uint32)
    err = np.abs(found[hit].astype(np.float64) - reference[hit].astype(np.float64))
    approx_error = np.abs(found[within].astype(np.float64) - reference[within].astype(np.float64)) if a.mode == "grid" else None
    boundaries = np.array([np.nextafter(lo, np.float32(-np.inf)), lo, np.nextafter(lo, np.float32(np.inf)), np.nextafter(hi, np.float32(-np.inf)), hi, np.nextafter(hi, np.float32(np.inf)), np.float32(-0.), np.float32(0.)], dtype=np.float32)
    np.savez_compressed(a.output_dir / "samples.npz", input_f32=x, coordinates=coords, offline_reference_f32=reference, hit=hit, table_result_f32=found, synthetic_boundaries_f32=boundaries)
    report = {
        "scope": "Offline f32 subtraction reconstructed from captured pre-softmax f32 scores; input and output comparison use the same NumPy exp implementation, so are self-consistency only, not independent implementation or native Exp. No proof.",
        "mode": a.mode, "range": [float(lo), float(hi)], "fraction_bits": a.fraction_bits if a.mode == "grid" else None,
        "seed": a.seed, "sample_per_case": a.sample_per_case, "capture_index_sha256": digest(index_path), "sources": sources,
        "input_count": int(x.size), "in_range_count": int(within.sum()), "outside_count": int((~within).sum()),
        "in_range_missing_exact_input_bits": int((within & ~hit).sum()), "matched_input_bits": int(hit.sum()),
        "matched_output_bits": int(eq.sum()), "output_comparison_denominator": int(hit.sum()),
        "max_abs_nearest_output_error_in_range": float(approx_error.max()) if approx_error is not None and len(approx_error) else None, "mean_abs_nearest_output_error_in_range": float(approx_error.mean()) if approx_error is not None and len(approx_error) else None,
        "max_abs_output_error_on_hit": float(err.max()) if len(err) else None, "mean_abs_output_error_on_hit": float(err.mean()) if len(err) else None,
        "entries": int(count), "entry_count_semantics": "grid slots; float32 keys may repeat" if a.mode == "grid" else "distinct float32 bit keys", "table_representation": ("u32 float32-bit keys and f32 values; explicit +0 and -0" if a.mode == "full-f32" and hi == 0 else "u32 float32-bit keys and f32 values; no implicit signed-zero key"), "synthetic_boundaries_status": "stored only; not queried or verified", "table_bytes": table_bytes,
        "table_disk_bytes": disk_bytes, "build_wall_seconds": seconds, "table_write_wall_seconds": disk_seconds, "build_time_includes_lookup": True,
        "peak_rss_kib_linux": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(), "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}},
        "samples_sha256": digest(a.output_dir / "samples.npz"), "keys_sha256": digest(a.output_dir / "keys.u32le"), "values_sha256": digest(a.output_dir / "values.u32le"),
        "first_missing_sample_indices": np.flatnonzero(~hit)[:128].tolist(), "first_output_mismatch_sample_indices": np.flatnonzero(hit)[~eq][:128].tolist(),
        "commitment": "not measured by this numeric script"
    }
    with (a.output_dir / "report.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: report[k] for k in ("mode", "entries", "table_bytes", "table_disk_bytes", "build_wall_seconds", "peak_rss_kib_linux", "input_count", "matched_input_bits", "matched_output_bits", "output_comparison_denominator", "outside_count", "in_range_missing_exact_input_bits")}, sort_keys=True), flush=True)

if __name__ == "__main__":
    main()
