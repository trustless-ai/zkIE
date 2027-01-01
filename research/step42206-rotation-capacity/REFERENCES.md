# Source and architectural references

- Architecture v1.6: https://gist.github.com/JimmyShi22/9df4ce71b1c61de76b31dce5866c898f/ceb8faa8eecbc0fbde793c76d349c18a414be54a ; read via native Git, including §2.2 and Research organization. No architectural norm change; no Gist mutation.
- Repository baseline: https://github.com/JimmyShi22/zkIE/tree/a3ff958439a18b6c3e403103798939e5084d77ab . `docs/architecture/workspace.md`, `directory-tree.txt`, and `research/common/README.md` checked before work and delivery.
- Previous calibration/selection design and original DeepProve provenance: [Step .20.5 references](../step42205-auto-precision-calibration/REFERENCES.md). This round reuses independently implemented common calibration unchanged; it does not import or vendor DeepProve.
- [Core constant rescale](https://github.com/JimmyShi22/zkIE/blob/a3ff958439a18b6c3e403103798939e5084d77ab/crates/zkie-core/src/protocols/division/constant_floor/mod.rs#L47), [Graph configured conversion](https://github.com/JimmyShi22/zkIE/blob/a3ff958439a18b6c3e403103798939e5084d77ab/crates/zkie-graph/src/node/op_node/rescale/configured.rs#L63), [range admission](https://github.com/JimmyShi22/zkIE/blob/a3ff958439a18b6c3e403103798939e5084d77ab/crates/zkie-core/src/protocols/range/mod.rs#L8).
- [Model LN precision checks](https://github.com/JimmyShi22/zkIE/blob/a3ff958439a18b6c3e403103798939e5084d77ab/models/gpt2-124m-block/src/config/precision.rs#L61), [ISqrt width checks](https://github.com/JimmyShi22/zkIE/blob/a3ff958439a18b6c3e403103798939e5084d77ab/crates/zkie-core/src/protocols/division/integer_sqrt.rs#L19), [Softmax fixed-precision admission](https://github.com/JimmyShi22/zkIE/blob/a3ff958439a18b6c3e403103798939e5084d77ab/crates/zkie-graph/src/node/op_node/causal_softmax/compute.rs#L155).

Production still fixes the current Score fraction in its Softmax validation;
accepting the new research-derived per-layer fractions would require later
explicit instance/contract integration. Numeric results do not amend that check.
