# Relocated research directory notes

These unchanged stage notes were moved from workspace.md. Historical reports and links remain authoritative.

### Isolated rotated-normalization numerical research

`research/step4220-rotated-layernorm/` reuses `research/common/numeric.py` and
archived .18/.19 fixtures for zero-channel RMS and original-float parameter fusion.
It is not a production OpNode or configuration. Native768 basis, integer changes,
conditional capacity and physical WTE-sharing tradeoffs are documented there;
none changes the approved single-Block graph, formats or port contracts.

## Activation outlier research archive

`research/step42201-activation-outliers/` owns only the original-model numerical
census, trace aggregation, contribution accounting and offline interventions.
It imports the shared wide integer reference through the existing full-model
research entry point. Raw weights and full traces remain in the authorized
evidence store; public aggregate statistics and hashes are separate from
production range contracts. No Model, Node, protocol or execution interface
changes are introduced by this archive.

Step 4.2.20.2 numerical-only unrotated residual experiments live in
`research/step42202-unrotated-residual/`, reusing `research/common/numeric.py` and
pinned historical fixtures. Instance candidates and conditional capacity analysis
are not imported by production models, graph operators or proof code. Sample
widths and estimated range storage are not accepted numeric contracts.

Step4.2.20.3 static channel reparameterization is isolated in
`research/step42203-static-channel-reparameterization/`. It freezes calibration
parameters before held-out numeric evaluation and reuses shared wide kernels.
No production config, runtime Scaling node, proof or certified range is added.
