# Synthetic Softmax Hint numerical probe

This independent research probe constructs a native binary64 linear → max → subtract → exp → sum → divide trace once, then independently quantizes each genuine boundary at multiple candidate scales. It outputs JSON Lines, retaining each original input, weight, bias, intermediate, output, seed and trace SHA-256 so every success or failure can be reproduced. Every sample is explicitly synthetic; it makes no claim about GPT-2 attention distributions or float32 fidelity. Actual data must be measured separately with recorded model revision, activation location, dtype and provenance.

Run on the authorized test host under its CPU coordination rules, for example:

```sh
python3 research/softmax-hint/numeric_probe.py --seeds 0 1 2 3 --sizes 2 8 32 --bits 8 12 16 > numeric.jsonl
```

The integer residuals inspect candidate exact fixed-point linear, maximum, subtract, direct exp-grid lookup, sum and division equations against separately quantized native intermediates. A nonzero residual is evidence that this candidate exact equation does not hold for that trace; an all-zero sample is not a cryptographic proof or an adopted numeric protocol. Exp table size is calculated, not allocated. Out-of-range shifts are explicitly recorded. The Goldilocks indicator checks logged values only, not complete multiplication or accumulator bounds, and must never be interpreted as a no-wrap proof. The test does not define a global rounding rule, error bound, commitment, range proof, verifier or proof success rate. The actual model verifier must establish its own complete, independently bound proof relations.

Native accumulation uses Python builtin `sum`; its floating-point accumulation behavior may differ across Python versions. The output records the version; bit-identical results across versions are not guaranteed.
