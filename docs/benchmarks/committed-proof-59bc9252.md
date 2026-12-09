# Committed-proof benchmark: `59bc9252`

Measured 2026-12-09 on a 64-thread Intel Xeon 6982P host with 495 GiB RAM, from the sharded-DAG committed-proof snapshot `59bc9252d5d5778ebeb85b4d69584ae680dce399`, not the later SharedTrace branch. Isolated harness copies used build/fixture compatibility adjustments. The paired runs use the same inputs and model weights and each starts with a fresh commitment. Timings are seconds; proof sizes are serialized bytes, not the verifier read-set size. Wall time includes overhead outside the three measured stages. These measurements do not replace the earlier README results from different proof paths.

| Case | Pass | Commit | Prove | Verify | Wall | Proof bytes | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| TimesFM | 1 | 18.625 | 153.793 | 4.607 | 178.741 | 114,589,520 | Verified |
| TimesFM | 2 | 18.622 | 154.872 | 4.612 | 179.851 | 114,624,144 | Verified |
| GPT-2, seq 16 | 1 | 7.614 | 107.856 | 0.870 | 116.983 | 22,414,205 | Verified; argmax 16/16 |
| GPT-2, seq 16 | 2 | 7.604 | 108.225 | 0.872 | 117.347 | 22,416,317 | Verified; argmax 16/16 |
| GPT-2, seq 512 | 1 | 12.984 | 856.455 | 3.986 | 874.866 | 96,126,831 | Verified; argmax 512/512 |
| GPT-2, seq 512 | 2 | 12.996 | 862.204 | 3.970 | 880.597 | 96,149,231 | Verified; argmax 512/512 |
| Gemma 3 270M, seq 16 | 1 | 15.387 | 327.919 | 2.113 | 346.616 | 42,560,645 | Verified; argmax 16/16 |
| Gemma 3 270M, seq 16 | 2 | 15.349 | 358.835 | 2.127 | 377.544 | 42,542,661 | Verified; argmax 16/16 |
| DeepSeek V2 Lite, seq 512 | 1 | 69.704 | 10,288.779 | — | 10,378.341 | — | Verification wrapper returned false; pass 2 not started |

The separate Gemma 3 sequence-shift check reported false for both seq-16 passes; the fixture has a three-token prompt, but the benchmark invoked the legacy shift helper with an empty prompt slice. That helper result is separate from the proof verifier and the reference argmax comparison. No successful seq-512 Gemma 3 proof is reported. For DeepSeek, the wrapper does not distinguish decoding failure from proof rejection, and no reference comparison ran after the failed verification assertion. The cause was not established.

## Follow-up: batch the Argmax selector openings

The committed path commits the one-hot selector table once, then performs a standalone WHIR opening at each claimed token position, cloning prover data for each call. In a timing-only Gemma 3 seq-512 run on the same fixture, the selector commitment took 2.964 s and the first 96 openings took 1,544.545 s (25m 45s). The run hit its planned 40-minute limit before proof generation completed. This is not a completed benchmark or evidence that cloning alone dominates.

At seq 512, the selector table has 512 rows, with padded widths of 262,144 (Gemma 3), 65,536 (GPT-2), and 131,072 (DeepSeek V2 Lite). All three take the same Argmax path; TimesFM does not. The older plain shard-DAG Gemma 3 README measurement did not include this committed-selector loop.

Investigate batching the openings against one selector commitment while still checking every claimed position. Compare with DeepProve's sequence-wide generation verification and batched PCS openings before selecting a design. Preserve the existing input/output binding, row-wise argmax semantics, and verification coverage. Keep the proof changes separate from this benchmark record.

Reference for the follow-up: [DeepProve, §3 and the Argmax appendix](https://eprint.iacr.org/2026/1112) and its [output-token selector verification](https://github.com/Lagrange-Labs/deep-prove/blob/099797630784ee3868d5755de439c2826439f4ff/zkml/src/layers/transformer/logits.rs#L1087-L1140). A verifier that already knows the full, statement-bound token sequence may be able to compute selector evaluations directly, avoiding selector commitments and openings rather than batching them. This is a design option, not a result measured in this report.

## CI repair archive

The [tested WHIR dev-dependency repair](patches/ci-restore-whir-test-deps.patch) is archived here verbatim from commit `b27042a`. It was validated against `c747209` (workspace library tests: 230 passed, one ignored), not applied to the historical benchmark source. The historical snapshot does not yet contain that vendored WHIR manifest; applying this patch directly would change the baseline. This PR is an archive only, not a candidate for merge.
