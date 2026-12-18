#!/usr/bin/env python3
"""Capture actual GPT-2 eager softmax calls; run only under a coord lease."""
import argparse
import hashlib
import json
import os
import platform
import struct
import sys
from pathlib import Path

# Set before importing the ML libraries. Never download or load remote code.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTHONNOUSERSITE"] = "1"

REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
EXPECTED_WEIGHTS = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
EXPECTED_CONFIG = "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True, type=Path, help="local frozen snapshot directory")
    parser.add_argument("--tokens", required=True, type=Path, help="fixed little-endian i32 IDs")
    parser.add_argument("--tokens-sha256", required=True)
    parser.add_argument("--output-dir", required=True, type=Path, help="new, task-owned directory")
    parser.add_argument("--threads", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output_dir.exists() or not args.output_dir.is_absolute():
        parser.error("output-dir must be an absolute, nonexistent path")
    if sha256(args.tokens) != args.tokens_sha256.lower():
        raise ValueError("token digest mismatch")
    raw = args.tokens.read_bytes()
    if len(raw) % 4 or not 2 <= len(raw) // 4 <= 128:
        raise ValueError("expected 2..128 little-endian i32 token IDs")
    tokens = list(struct.unpack("<" + "i" * (len(raw) // 4), raw))
    if any(x < 0 or x >= 50257 for x in tokens):
        raise ValueError("invalid token ID")
    if args.snapshot.name != REVISION or not args.snapshot.is_dir():
        raise ValueError("expected fixed official snapshot revision directory")
    weights = args.snapshot / "model.safetensors"
    config = args.snapshot / "config.json"
    if sha256(weights) != EXPECTED_WEIGHTS or sha256(config) != EXPECTED_CONFIG:
        raise ValueError("official snapshot digest mismatch")
    cfg = json.loads(config.read_text())
    if (cfg["n_layer"], cfg["n_head"], cfg["n_embd"], cfg["vocab_size"]) != (12, 12, 768, 50257):
        raise ValueError("unexpected model config")
    args.output_dir.mkdir(parents=False, exist_ok=False)
    for name in ("HF_HOME", "XDG_CACHE_HOME", "TORCH_HOME", "MPLCONFIGDIR"):
        os.environ[name] = str(args.output_dir / "_cache" / name.lower())
    sys.dont_write_bytecode = True
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    import numpy as np
    import safetensors
    import torch
    import torch.nn.functional as functional
    import transformers
    from transformers import GPT2Model
    from transformers.models.gpt2 import modeling_gpt2

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    model = GPT2Model.from_pretrained(
        str(args.snapshot), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, attn_implementation="eager", dtype=torch.float32,
    )
    model.eval()
    if model.config._attn_implementation != "eager":
        raise RuntimeError("eager attention is required")
    records = []
    original_softmax = functional.softmax
    seq = len(tokens)
    expected_shape = (1, 12, seq, seq)

    def capture(input, *pos, **kw):
        # This is the exact tensor received by the original PyTorch operation;
        # the result is the same object returned to the unmodified forward.
        output = original_softmax(input, *pos, **kw)
        if (tuple(input.shape) == expected_shape and
                sys._getframe(1).f_code is modeling_gpt2.eager_attention_forward.__code__):
            dim = kw.get("dim", pos[0] if pos else None)
            if dim not in (-1, 3):
                raise RuntimeError("unexpected softmax axis")
            records.append((input.detach().cpu().numpy().copy(),
                            output.detach().cpu().numpy().copy()))
        return output

    functional.softmax = capture
    try:
        with torch.inference_mode():
            result = model(input_ids=torch.tensor([tokens], dtype=torch.long), use_cache=False)
    finally:
        functional.softmax = original_softmax
    if len(records) != 12 or tuple(result.last_hidden_state.shape) != (1, seq, 768):
        raise RuntimeError(f"capture coverage mismatch: {len(records)} softmax calls")
    valid = np.tril(np.ones((seq, seq), dtype=bool))
    stats = []
    arrays = {}
    for layer, (scores, probabilities) in enumerate(records):
        if scores.dtype != np.float32 or probabilities.dtype != np.float32:
            raise RuntimeError("unexpected attention dtype")
        finite = scores[0, :, valid]
        masked = scores[0, :, ~valid]
        pvalid = probabilities[0, :, valid]
        pmasked = probabilities[0, :, ~valid]
        if not np.all(np.isfinite(finite)) or not np.all(np.isfinite(probabilities)):
            raise RuntimeError("nonfinite valid score or probability")
        if masked.size and not np.all((masked < -1e20) | np.isneginf(masked)):
            raise RuntimeError("causal mask not observed in all future positions")
        if masked.size and not np.all(pmasked == 0):
            raise RuntimeError("nonzero future probability")
        if not np.allclose(probabilities.sum(axis=-1), 1.0, rtol=1e-5, atol=1e-6):
            raise RuntimeError("softmax rows do not sum to one")
        arrays[f"layer_{layer:02d}_scores"] = scores
        arrays[f"layer_{layer:02d}_probabilities"] = probabilities
        stats.append({"layer": layer, "shape": list(scores.shape), "dtype": str(scores.dtype),
                      "valid_count": int(finite.size), "masked_count": int(masked.size),
                      "valid_min": float(finite.min()), "valid_max": float(finite.max()),
                      "prob_min": float(pvalid.min()), "prob_max": float(pvalid.max()),
                      "mask_negative_infinity_count": int(np.isneginf(masked).sum()),
                      "mask_finite_min": float(masked[np.isfinite(masked)].min())
                         if np.any(np.isfinite(masked)) else None})
    np.savez(args.output_dir / "attention.npz", **arrays)
    report = {"model": "openai-community/gpt2", "revision": REVISION,
              "weights_sha256": EXPECTED_WEIGHTS, "config_sha256": EXPECTED_CONFIG,
              "token_sha256": args.tokens_sha256.lower(), "token_count": seq,
              "seed": args.seed, "threads": args.threads, "device": "cpu",
              "attention_implementation": "eager", "capture": "actual torch.nn.functional.softmax arguments and result",
              "python": sys.version.split()[0], "torch": torch.__version__,
              "transformers": transformers.__version__, "safetensors": safetensors.__version__,
              "numpy": np.__version__, "platform": platform.platform(), "layers": stats}
    with (args.output_dir / "manifest.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"layers": len(stats), "token_count": seq, "capture": "verified", "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
