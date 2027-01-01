# Reference provenance

Read DeepProve commit `f79de4324971855517f98f1bad96be33ed87d058`:

- [LLMInferenceObserver](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/quantization/strategy/llm.rs): representative sequences drive an inference tracker; observed ranges feed model quantization. It resets inference cache between sequences and validates context length.
- [ScalingFactor](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/quantization/mod.rs): a real interval and target integer domain determine a floating scale; input/weight/output scale ratios support requantization.
- [Tracker](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/quantization/strategy/llm_tracker.rs): accumulates inference ranges used by that strategy.

This experiment independently implements calibration using existing zkIE research kernels. Its scales are powers of two; Q/K/V have separate Block-level Port precision, selected sequentially from integer upstream activations. Only24 calibration sequences may affect selection, followed by frozen held-out evaluation. No DeepProve code was copied, translated, vendored, or added as a dependency. The repository README refers to its [custom license](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/LICENSE); this is provenance, not a licensing determination.
