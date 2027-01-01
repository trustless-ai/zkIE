# Step 4.2.20.1 — Activation Outlier Investigation

Base ea9e085, same Draft PR58 / step4220-rotated-layernorm. Research only:
original unrotated GPT-2, existing .18 full integer reference, no production or
proof changes. Preserve .18/.19/.20 evidence and all existing conclusions.

1. Freeze seed, tokenizer/checkpoint and >=300 unique stratified base inputs
   (prose/code/numbers/multilingual/random/repeated tokens). Add explicitly
   labelled paired controls; report first-ID diversity and generated-template
   limitations. Unique sequences are not a claim of population independence.
2. Run native FP32 and existing wide integer reference through all12 blocks.
   Record all-token/channel hidden states, stage increments, outlier thresholds,
   integer widths and complete layer2 token0 channel447 MLP contributions.
   Check exact integer reconstruction and FP32 accumulation-error bounds.
3. Reuse saved states for positional/ID/context aggregation, token0 causal-prefix
   checks, logit lens and storage/rotation estimates. Separately run narrowly
   scoped actual downstream FP32 ablations with ordinary control channels.
4. Compare physical WTE column extremes/decoded tokens and numerical effects;
   correlation, lens perturbation and causal downstream intervention remain
   distinct. No token-identity or universal range claim from sample association.
5. Test research entry points and boundary/statistical helpers, publish aggregate
   CSVs/plots, source pins and reproduction instructions. Raw traces remain in
   internal evidence. Native push same branch, update Draft PR, manager RELEASED.

Manager lease must precede remote execution. Up to4 independent single-thread
research workers only if approved; no production parallelism changes. Fixed
thresholds in real hidden-state units: |x|>8,32,128,512, plus signed-width counts.
Historical nine inputs are separate controls, not counted toward300 new bases.
