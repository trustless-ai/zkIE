# Exp table construction study

This is an offline numerical and static commitment study, not a Softmax or lookup proof. The sampled pre-softmax scores come from pinned GPT-2 snapshot `607a30d783dfa663caf39e06633721c8d4cfcd7e`, float32 CPU eager attention. Internal Exp operands and results were **not captured**. Row maximum and float32 subtraction were reconstructed from captured scores; NumPy 2.4.6 computed both reference Exp and table values. Bitwise matches therefore show **same-implementation self-consistency**, not agreement with the original internal Exp or an independent implementation. These are not proof success rates.

Two pinned token sources were evaluated at 16, 32, 64, and 128 tokens. Prefixes of each source are correlated. Seed 173 sampled up to 50,000 causal entries per case without replacement: 339,168 total. Capture index SHA-256: `8f5d2887372e8ae00702304ff7513f80e314730d3abe9b5fef4d50995f1e179c`. Each result records capture and token hashes, sampled coordinates, input bits, reference and hit mask. Synthetic boundary values are saved but **not queried or verified**. These observations establish no general coverage or error bound.

## Actual built tables

Table sizes count both u32 input bits and u32 output bits. Build time includes lookup but excludes input capture and disk write; peak RSS is the whole Python process, including sample processing. Python 3.11.6, NumPy 2.4.6, OMP / OpenBLAS / MKL thread settings 2. Times are single measured runs.

| Table | Entries | Bytes | Build s | Write s | Peak RSS KiB | Input bit hits / 339,168 | Output matches / hits | Nearest-grid max abs error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| grid 4 fractional bits | 3,073 | 24,584 | 0.001764 | 0.000179 | 210,400 | 15,250 | 15,250 / 15,250 | 0.0306687355 |
| grid 8 fractional bits | 49,153 | 393,224 | 0.001955 | 0.000239 | 212,440 | 15,297 | 15,297 / 15,297 | 0.00193083286 |
| grid 12 fractional bits | 786,433 | 6,291,464 | 0.004565 | 0.001500 | 210,188 | 16,094 | 16,094 / 16,094 | 0.000119268894 |
| grid 16 fractional bits | 12,582,913 | 100,663,304 | 0.055883 | 0.014209 | 331,244 | 29,290 | 29,290 / 29,290 | 0.00000762939453 |
| sparse observed float32 bit keys | 274,365 | 2,194,920 | 0.096878 | 0.000493 | 210,364 | 339,168 | 339,168 / 339,168 | — |
| all float32 bits in `[-192, 0]`, both signed zeros | 1,128,267,778 | 9,026,142,224 | 2.683039 | 1.464531 | 8,998,360 | 339,168 | 339,168 / 339,168 | — |

Grids cover slots over `[-192, 0]`, **not** every representable float32 in that range. They have no implicit negative-zero key; some slots may map to identical float32 keys. Nearest-grid residual compares reconstructed inputs to NumPy table outputs and does not imply a bitwise hit or approved rounding semantics. The sparse table is built from the same queries used to measure it; it demonstrates only coverage of those queries. All samples above were numerically in range; missing grid keys are not out-of-range inputs.

Two more complete float32-bit tables were built: `[-1, 0]` has 1,065,353,218 entries, 8,522,825,744 bytes, build 2.494376 s, peak RSS 8,506,764 KiB; 32,678 / 339,168 samples were in range and all 32,678 hit and matched. `[-1.1754943508222875e-38, 0]` has 8,388,610 entries, 67,108,880 bytes, build 0.189442 s, peak RSS 250,412 KiB; 15,247 / 339,168 samples were in range and all 15,247 hit and matched. Both include +0 and -0; outside inputs are not counted as table hits. Full-interval results remain same-NumPy comparisons.

## Separate offline Exp implementation comparison

On the same 339,168 reconstructed float32 inputs, a post-hoc NumPy 2.4.6 versus PyTorch 2.9.1+cpu `torch.exp` comparison found **211,105 / 339,168** bitwise equal and 128,063 different, with maximum absolute difference `1.1920928955078125e-7` and mean absolute difference `2.1286184865237984e-9`. The previous stored NumPy reference matched a new NumPy computation on **339,168 / 339,168** inputs. The source NPZ SHA-256 was `fec84c80463c120db55feeb86c2a2012b5cf4c8f9ca706876773e7116795567a`; the saved mismatch NPZ SHA-256 was `9ba4fda54a0bb44b34f08809ff66d352b44a0295423fb91a86a623ada5d09880`. This comparison used two CPU threads. Neither implementation result is a captured native model Exp or a proof; the comparison does not establish which implementation agrees with the internal fused operation.

To reproduce, supply that exact NPZ via `$COMPARE_SAMPLES`, use the versions above and a new output directory, and obey the same coordination and resource limits:

```sh
python3 -B research/gpt2-attention/compare_exp_implementations.py \
  --samples "$COMPARE_SAMPLES" --output-dir "$OUT_COMPARE" --threads 2
```

## Static WHIR commitment experiment

`exp_whir_commit` commits stored u32 key and value vectors separately, each u32 mapped exactly into Goldilocks. Inputs are zero-padded to a power of two; original length and padding must be bound by any separately specified interpretation. Both prover-data objects stay live during the second commitment. These measurements used a debug build and 32-bit security / PoW 10 **research parameters**, not production security claims. This measures static vector commitments only: it neither authenticates lookup membership nor proves that values are Exp outputs.

| Table | Original entries | Padded entries | Key commit s | Value commit s | Combined commit s | Process peak RSS KiB |
|---|---:|---:|---:|---:|---:|---:|
| grid 4 | 3,073 | 4,096 | 0.034851 | 0.034830 | 0.070158 | 3,196 |
| grid 8 | 49,153 | 65,536 | 0.557741 | 0.557537 | 1.115853 | 8,584 |
| grid 12 | 786,433 | 1,048,576 | 8.991794 | 8.987869 | 17.980689 | 94,004 |
| grid 16 | 12,582,913 | 16,777,216 | 144.988510 | 145.001889 | 289.991291 | 1,461,092 |
| sparse sampled | 274,365 | 524,288 | 4.494352 | 4.492512 | 8.987607 | 48,436 |

Grid 16 overall process time including input loading and setup was 290.955296 s. The first launch failed on a CLI integer parse error before any commitment calculation; the row above is the subsequent corrected launch, not a retry after an ambiguous computation. The full float32-range commitment was not measured; table construction alone does not establish its feasibility within a resource limit. Loading, field conversion, backend setup, and separate commit timing are logged independently; peak RSS is cumulative.

## Reproduction

Use a new output directory per run, the captured index and files identified above, and the stated Python/NumPy versions. Apply machine-specific CPU, memory, and time limits and obtain any required coordination first. Captured tensors are required; the placeholders below are operator-supplied, not bundled model data.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python3 -B research/gpt2-attention/build_exp_tables.py \
  --capture-root "$CAPTURE_ROOT" --output-dir "$OUT_GRID12" \
  --mode grid --min=-192 --max=0 --fraction-bits 12 \
  --seed 173 --sample-per-case 50000 --max-entries 786433
python3 -B research/gpt2-attention/build_exp_tables.py \
  --capture-root "$CAPTURE_ROOT" --output-dir "$OUT_SPARSE" \
  --mode sparse-f32 --min=-192 --max=0 \
  --seed 173 --sample-per-case 50000 --max-entries 339168
python3 -B research/gpt2-attention/build_exp_tables.py \
  --capture-root "$CAPTURE_ROOT" --output-dir "$OUT_FULL" \
  --mode full-f32 --min=-192 --max=0 \
  --seed 173 --sample-per-case 50000 --max-entries 1128267778
cargo run --locked --offline -p zkie-core --example exp_whir_commit -- \
  1048576 "$OUT_GRID12/values.u32le" "$OUT_GRID12/keys.u32le"
```

For grid 4, 8, or 16, change `--fraction-bits` and use a `--max-entries` of at least 3,073, 49,153, or 12,582,913 respectively. The complete table is large; `--max-entries` guards allocation but is not an OS resource limit. Each `report.json` identifies exact table and sample hashes. No model weights, captured tensors, or absolute machine paths are stored here.
