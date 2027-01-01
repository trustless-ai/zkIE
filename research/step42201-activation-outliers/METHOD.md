# Scope and interpretation

## Corpus

Seed4220101 produces six strata of50 unique sequences: generated English prose,
code, numeric text, multilingual text, uniform token IDs and repeated token IDs.
Lengths8,13,16,31,60,64,96,128,256,500,512,997,1024 are represented in each
stratum. This is deliberately structured stress sampling, not an IID corpus or
300 independently authored documents. The multilingual template starts with its
case number and a Latin topic word; its50 distinct first tokens are therefore
numeric prefixes, not evidence of50 different language-initial words. Prose/code
also reuse templates and some first tokens. Report actual first-ID counts.

Twelve additional paired sets (72 sequences) are excluded from the300 base
count. Each has a random64-token anchor, first-only replacement, suffix-only
replacement, repeated first token, first/position31 swap and128-token extension.
A swap changes both position and prefix context; it is not an isolated positional
intervention. A repetition removes token-identity variation but position and
causal history still differ. No historical baseline is counted as a new sample.

## Measurements

All12 Block outputs (after Residual2, before next LN) retain every token/channel
in internal FP32 and Q12 arrays. Real hidden units use thresholds8,32,128,512;
Q12 raw integers and minimal two's-complement widths are separately reported.
Per-stage exact integer extrema and old contract violations come from the
existing wide reference observer. Overflow beyond host or field bounds is a
measurement, never permission to wrap or silently clip. SchemeA arithmetic and
all existing input lookup tables are unchanged.

The main Layer2 contribution is **zero-index block2, third Block**, MLP c_proj
output before Q26→Q12 and Residual2, token0 channel447. Each3072-term array and
bias is retained. Integer reconstruction is exact Python-integer summation.
FP32 activations/weights are multiplied/summed in float64 for accounting and
compared against native FP32 accumulation with gamma_n rounding allowance; it
is not claimed to reconstruct the native reduction bitwise. The Q14 activation
already contains upstream integer approximation; Q12 weights/bias use the
historical static quantization. Q26 bias is Q12 bias×2^14. Final MLP rescale is
half-offset Floor, not nearest-even. Top-k rankings use absolute product size;
`signed_over_net` can exceed100% under cancellation and is undefined for zero
net. `abs_over_sum_abs` is the non-cancelling concentration measure.

FP32 causal-prefix comparisons report raw maximum differences and changed counts,
plus a predeclared diagnostic `atol=.005, rtol=1e-5` check. This is an engineering
comparison tolerance for different matrix shapes, not a proved network error
bound. Integer prefix comparisons require exact equality.

## Lens versus causal ablation

The lens applies the true Final LN and tied WTE head directly to frozen hidden
states after Block2 or11, at token0 or last token. Channel0/0.5 scaling changes
only this diagnostic readout, not downstream model states. Actual causal runs
instead change one post-Block2 residual coordinate and recompute Blocks3–11 and
Final LN/head in native FP32. Channels138/378/447 are compared with predeclared
ordinary controls0/100/500. Both final token0 and last-token logits are measured;
editing a later position must not affect token0. Twelve representative cases
(two per stratum, lengths16/64) are selected by fixed case suffixes before
observing their effects. These interventions are not retraining, formal causal
identification of a semantic feature, or integer-model ablation.

## Offline representation study

Compare original observed Q12 widths, separate widths for three named channels,
separate token0/later widths, a native3D orthogonal Q3 mixing of only those three
channels, and the previous full768D Q3⊗H256 transform. No padding/cropping occurs.
The rotation experiment transforms saved hidden states and rounds once for
storage analysis; it does not rerun a rotated model. Per-case bit packing is an
optimistic sample-specific estimate, not a frozen range contract or measured
proof cost. A deployable fixed contract must cover all supported inputs with
independent mathematical justification, not this corpus maximum.

## Background

[arXiv:2604.14722v1, Appendix A.2](https://arxiv.org/html/2604.14722v1#A2.SS2)
identifies138/378/447 in its first-position positional-signal analysis. It is a
motivation for these coordinates, not validation of our checkpoint, inference
implementation, or a token-identity interpretation. Our actual projection
contributions, paired controls and downstream interventions are separate evidence.

The base-only storage table is deliberately checked again on all72 paired
controls. These are not included in base prevalence estimates. Any observed
counterexample to a base-only width recommendation is separately listed in
`counterexamples.json`; sample-specific storage savings cannot override it.
