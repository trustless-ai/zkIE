# Reference provenance

DeepProve source pin remains `f79de4324971855517f98f1bad96be33ed87d058`.
The original files were read again for this task. File hashes are retained in
`../step4219-numeric/reference-pins.json`; this is a design reference, not a
dependency or a source translation.

- [GPT-2 quantization](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/quantization/llm_quant/gpt2.rs): applies the GPT2RMSNorm graph transformation before embedding/projection rotations. It also transforms attention coordinates. Our experiment does not assert identical transformed weights or outputs.
- [Rotation](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/quantization/llm_quant/rotation.rs): native non-power-of-two widths use block Hadamards around a permutation. This differs from our independently constructed `Q3⊗H256`, whose constant direction is deliberately coordinate zero.
- [GPT2RMSNorm transformation](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/model/transform/impls/gpt2rmsnorm.rs): changes normalization and following static parameters, centers relevant residual producers, and treats the final projection separately. It is not an equivalence claim for the quantized Scheme A stages.
- [README](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/README.md) directs readers to the custom [LICENSE](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/LICENSE). Existing permissive Cargo metadata is not treated as authorization to copy implementation. No source was copied, translated, vendored, or added as a dependency.

[Ran-Milo, Ofek and Mendel, *A Mechanistic Account of Attention Sinks in GPT-2:
One Circuit, Broader Implications for Mitigation*, arXiv:2604.14722v1,
Appendix A.2](https://arxiv.org/html/2604.14722v1#A2.SS2) identifies coordinates
138,378,447 as outliers in first-position effective positional encoding. The
paper relates the phenomenon to first-layer MLP processing of positional signal
and query/key structure, rather than a particular first-token identity. This is
background for examining those coordinates. It does not identify the exact
zkIE checkpoint/input pin or establish the cause of every numerical difference
in these experiments. Our pin-specific measurements remain separate evidence.

Local numerical definitions reused: `research/common/numeric.py` for exact
integer-reference arithmetic and Scheme A constants; `.18` frozen corpus and
FP32 reference; `.19.2` native rotation and explicit-inverse control. See the
phase report and reproducibility manifest for actual executed source hashes.
