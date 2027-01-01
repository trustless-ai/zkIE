# Development guide

Use the workspace dependency direction described in [architecture](../architecture/workspace.md). Add a reusable mathematical protocol in Core; add operator semantics, data binding and claim routing in Graph; add a generic execution strategy in Engine; add a model by composing those interfaces in a model crate. Do not add model-specific branches to Engine.

Use snake_case for files and directories and PascalCase for types. Put shape, precision, scale, ranges and conversion rules in explicit instance configuration. Tensor operators own their internal relations. Keep public protocol versions, transcript labels and serialized encodings stable unless a separately reviewed protocol change requires a new version.

Run workspace Debug and Release test-target compilation and the tests affected by the change. For structural changes to a verifier, verify an existing saved proof with the new verifier as well as running negative controls. Follow [the testing strategy](../testing-strategy.md); old long-running proofs are stage-gate tests, not automatic daily tests. Use the commit recorded in a historical report to reproduce historical measurements.

The earlier organization and compatibility report is in [the structure research record](../../research/step421-structure/RESULTS.md).

## Rust modules

Declare child modules in their owning `mod.rs` or same-name module file; use normal `use` paths rather than loading another layer’s files with `#[path]` or `include!`. Node implementations and their relation modules belong to the relevant Node. Plan consumes the Node interface; it does not declare Node implementation files. Keep Node, Port, Edge and Claim definitions in their respective modules. Document any exception or work that needs an execution-interface or proof-encoding redesign.

The formal real-input Model entry is `zkie_gpt2_124m_block::model::block::Gpt2Block`; the independently tested LayerNorm component is `zkie_gpt2_124m_block::model::component_test_support::layer_norm::LayerNormComponent`; the graph operator is `zkie_graph::node::op_node::layer_norm::LayerNorm`. Configuration stays per instance. The module ownership and compatibility record is [here](../../research/step421-modules/RESULTS.md).

## LN and fused projection

The independently tested projection component is `zkie_gpt2_124m_block::model::component_test_support::qkv::ProjectionComponent`; new composed execution extends `model::block::Gpt2Block`. The reusable projection instance is `zkie_graph::node::op_node::linear::Linear`; matrix protocol components belong to Core and their graph adapters belong to Graph. The model supplies tensor shapes, Q12 ranges and the quality target, binds the resulting graph and configuration, and forwards the virtual hidden-state claims to the LayerNorm producer. The [QKV study](../../research/step422-qkv/README.md) contains fixture requirements and reproduction commands.

## Delayed requantization

When connecting each new downstream tensor operator, reassess the producer output precision and the consumer requirements. Prefer retaining the natural accumulator precision, or combining conversions, when the full integer ranges, field capacity and error budget permit it. Bind the selected precision, any exact scaling and the resulting range contracts to the graph configuration. A later operator may require a different output representation; use an explicit verified conversion when needed. This is a design preference, not permission to omit necessary integer or range constraints.

For the 64-token attention score model, run the captured-input Model tests in
`models/gpt2-124m-block/tests/attention_score_model.rs` with the fixture and
reference paths specified by the `ZKIE_QKV_DIR`, `ZKIE_SCORE_REFERENCE` and
`ZKIE_SCORE_PROOF` environment variables. See the Step 4.2.3 plan for the
integer-domain and validation requirements.

## Causal Softmax

The tensor operator is `zkie_graph::node::op_node::causal_softmax::CausalSoftmax`; the internal real-input component is `zkie_gpt2_124m_block::model::component_test_support::causal_softmax::CausalSoftmaxComponent`; the formal entry remains `model::block::Gpt2Block`. Its static tables, mask, Q51 score, Q14 selection rule and chosen output index precision belong to the frozen node instance. The model connects the Softmax input to the committed score relation and the existing QKV/LN claims. Reproduce the real-input test and independent saved-proof verification using the environment variables and commands in the Step 4.2.4 report. A table digest authenticates approved constants and does not itself prove the transcendental values.

## Execution resources and tensor relations

Use `config::execution::ExecutionConfig` to select the PCS worker count; the default is 64 and one selects serial PCS execution. Create `ExecutionResources` once, supply them through `ModelParameters.resources` to the Block and verifier, and do not place the worker count in a numeric contract or ProofDAGId. The pool is used by PCS internals only. Add reusable tensor relations under `zkie-core::protocols::tensor`; operator-specific bound and table selection logic belongs in its Graph node.

### Softmax execution and evidence (Step 4.2.4.2)

Causal Softmax uses a per-instance frozen numerical configuration and a row-shared dynamic C. Its v2 relation permits all values satisfying the authenticated lookup and configured normalization constraint; it does not prove inference's search for C. See `research/step4242-softmax/ERROR-BOUND.md` for the conditional error bound and table assumptions. Execution resources must be constructed by Engine and supplied to the model, including separately constructed verifiers; Core does not create a default PCS pool. `research/step4242-softmax/REPRODUCE.md` describes the actual 64-token entry point and acceptance evidence.

The final Step 4.2.4.2 resource audit supplies explicit PCS resources to framework test fixtures and standalone examples. Legacy standalone model entry points obtain a shared serial pool through Engine; the full model still uses the caller-supplied execution configuration. Core does not create a default pool. See `research/step4242-cleanup/REPORT.md` for the workspace and Q14 regression.

## Fixed tensor capacities

Models declare an ordered capacity list. Freeze each DataNode's native shape and valid domain and derive Port shape copies from that DataNode. Select and initialize only the requested bucket; the verifier obtains its approved execution commitment from a trusted registry. Bind length, graph selection, padding and masks to the request. Broadcast mappings and lookup domains must be explicit; prove masks and partial valid regions rather than assuming a full broadcast identity. See the [tensor-shape architecture](../architecture/tensor-shape.md) and the associated experiment report.

## Real model entry and tensor axes

Keep model parameters in `config/parameters.rs`, lifecycle and composition in `model/block.rs`, and GPT-2-specific publication binding in `model/publication.rs`. Engine owns the approved-bucket registry and generic resources. Reuse `zkie_core::protocols::tensor::axis_map::AxisMap` for axis mapping, and keep Node-specific claim wiring in Graph. Distinct broadcast-bit, broadcast-sum and repeated-prefix relations retain their own semantics and encodings.

## One Block lifecycle

Only `model::block::Gpt2Block` implements Model for the real GPT-2 Block. Block owns the public request, output, statement, commitments, witness and proof types, binds one request context and orchestrates inference. Internal components organize graph relations and carry raw intermediate witness data rather than nested Model contexts. The hidden `component_test_support` namespace and integration-test adapters provide isolated component regression, not additional formal Model entries. Extend the existing Block graph and components for subsequent operators.

### Intermediate claims

For an intermediate produced by another relation, keep its claim virtual by
default and route it through the producer. Use the generic claim merger for
multiple consumers, with each evaluation and request bound in the transcript.
Do not treat a merge as an authenticated terminal. Explain a commitment boundary
when an existing protocol needs it or when there is a concrete measured reason.
Compute-time witness storage does not itself require a commitment. Add tests for
incorrect and missing claims, mergers and producer reductions.

A natural-precision Linear output claim can reduce directly through the
general Linear proof to its input and authenticated static weight; a public
output evaluation need not be committed merely to supply that claim.
A logical tensor view can be passed to Linear compute without constructing a
second row-major integer tensor. See the
[projection design](../../research/step4261-projection/DESIGN.md).

## Tensor operator instances and bounded implementations

A mathematical tensor operator should use a shared OpNode implementation. Each
model instance supplies an independently frozen precision, shape and numeric
contract. Graph compilation selects an available direct or limb implementation
from the enforced ranges, and rejects unsupported configurations. Numerical
semantics that differ between instances or from an older operator must be
reported and bound to the graph identity; sharing an interface does not imply
identical output. Core supplies reusable relations, Graph owns the operator and
claim wiring, Engine owns general execution, and Models compose instances.

## LayerNorm and deferred input claims

The real Block configures LN1 and LN2 as instances of the same Tensor
LayerNorm. A separate Rescale node performs the signed floor conversion into
LN2; derive its shift and checked range from the frozen ports. A deferred
input represents an obligation returned to the caller, not an already closed
claim. The enclosing execution must merge all claims of the same source and
route them to its producer, or evaluate an authenticated public input. Keep
remainder and range constraints and the request binding intact. The historic
B/D experiments and their original buildable revision are indexed in
[the archive](../../research/step428-final/ARCHIVE.md).


## Where new code goes

Put a new general protocol in Core; a DataNode or binding adapter in Graph
`node/data_node`; a tensor OpNode and its relations in its own Graph
`node/op_node/<operator>/` directory; a generic execution or request-claim
facility in Engine; and model-specific configuration, graph wiring and
lifecycle composition in the appropriate model crate. Put experimental
implementations, evidence and reproduction instructions in `research/`.
Use standard Rust module declarations matching the physical paths. Prefer one
Tensor OpNode per mathematical operation, with explicit instance configuration;
split it only for a demonstrated execution, sharing or proof benefit. Reduce
virtual claims to their producers where supported, and retain any terminal or
protocol commitments required for binding. A module move must preserve protocol
identifiers, transcript labels and serialized formats unless a separate
protocol change is explicitly approved.


For table activations, record the actual checkpoint variant, input conversion,
rounding/tie rule and table-outside behavior. Freeze those values and the approved
table digest in the node configuration. Do not infer tail correctness from the
observed input histogram. Return virtual input claims to their existing producer,
authenticate a native-sized static table once, and keep all branch/index/remainder
constraints. Numerical table-generation certificates and native FP32 comparisons
belong in research; production Compute consumes deterministic integers.

For symmetric lookup transformations, prove integer rounding compatibility,
including tie parity, before replacing the table. Reuse authenticated bit
roots through Core adapters; a derived sign must refer to the rounded value,
not the original input. Padded lookup domains do not remove valid-index
requirements. Report actual nested PCS/range counts rather than table-size
reductions alone.

Dynamic requantization must name its signed tie policy and freeze its offset,
range and scale in the DAG. Use Core division/constant_floor and Graph
rescale/configured; do not add operator-specific RNE/parity protocols.
Nearest-up is not nearest-even. Test positive and negative half points and
their adjacent integers. Keep static table quantization and mathematical
floor division unchanged unless explicitly authorized. Preserve prior replay
assets and version the model/proof when numerical semantics change.


For a new Block component, keep local operator state independent of upstream
ownership. Block owns the states; borrowed model-composition contexts express
dependencies. Put global stage timings in Block/Engine, not on a neighboring
operator. Do not replicate quotient/remainder storage already owned by the
Core conversion Witness. Keep actual producer data needed by later consumers.

Specify rounding at the model instance, propagate it through Compute and proof
configuration, and bind it to ModelDefinitionId and ProofDAGId. A shape/precision
match is not a range-compatibility certificate. Report observed output intervals
and authenticated producer intervals separately. Do not silently clamp outputs
or widen the next consumer merely to enable chaining.

Pure module moves retain protocol identifiers and encoding. Current Graph
rescale/relation is the common binding adapter. Legacy nearest-even exists only
for historical arithmetic regression dependencies under Graph research; new
production conversions must use the configurable Core relation.

For the real-model benchmark, ZKIE_PCS_THREADS selects the shared PCS worker count (default 64). Keep scheduling and non-PCS computation serial; do not apply an unintended CPU affinity limit. Research parameter preflight is documented in research/step4216-pcs64-whir/.


### PCS requests and identities

Use Engine pcs for request ownership and Core pcs/whir for backend operations.
Do not add a Node preparation method or move commitment after its dependent
challenge. Name reusable data by a canonical protocol source, frozen encoding
and part; equal bytes do not authorize merging different sources. Reuse immutable
published static handles. Requests at different points remain separate obligations,
even when one native opening covers them. A later transcript event is a barrier;
request finalization must complete before Model verify returns success. See the
Step 4.2.17 report for actual migrated paths and remaining limitations.

For managed opening aggregation, bind the complete root/layout, evaluation point,
value and origin receipt before every dependent challenge; never merely remove a
flush. Finalization rejects unclosed contexts, missing/extra batches and conflicting
values. Changing this transcript requires matching Prover/Verifier and wire/model
versions. Use ZKIE_MAX_STACKED_VARIABLES in research Model runs to choose the frozen
physical policy; it is not a numeric precision setting. Default remains 20.


## Forward PCS collection and fraction-tree lookup

Keep Node compute/prove/verify unchanged. Graph Compute traces may retain generic
integer protocol columns and deterministic bit recipes; Engine registers them by
logical instance/role/part and seals compatible groups before relation challenges.
Registration does not commit. Never identify different logical tensors by their
bytes. A publication registry owns static roots separately from request witnesses.
Use the existing contexts for terminal receipts and require final batch closure.
Do not introduce speculative proof traversals to discover commitments.

Core `protocols/lookup/fraction_tree` reduces virtual fraction layers to original
lookup leaves. A caller must bind and authenticate those leaves, enforce nonzero
root denominators and the cross-multiplied root equality, and preserve tagged
prefix/endpoint rules. The standalone tree is not an authenticated lookup proof.
Historical inverse wires require their recorded verifier. Tests and measurements
for this migration are in `research/step42172-logup-global/`.

## Stacking capacity checks

Before raising a physical grouping cap, preflight the exact backend parameters and FFT domain without allocating the target tensor. Then admit memory from actual native shapes/padding under the granted resource limit. Passing Engine's addressability check does not imply that every backend/security/domain combination is supported. Never raise PoW or change security targets to make a benchmark pass without authorization. Keep static publication and dynamic request scopes separate, and report real physical opening groups rather than logical-request counts. Key-only identity construction must not allocate a temporary FFT/backend; preserve its canonical bytes and replay compatibility. Research probes belong in Research, exposed only through test/research features.

## Native PCS grinding

Use the Engine-provided pool for native WHIR grinding. Do not enable the shared p3-maybe-rayon parallel feature globally: audit both normal and all-feature dependency trees. Keep the isolated pinned challenger source identical to upstream and record provenance/license. Core measurements may wrap calls but must delegate challenge sampling and witness checks unchanged. Report actual nonzero grinding calls and wall time separately from inclusive Opening time; parallel search has stochastic stopping times, so preserve multiple samples and all regressions. Independent proof bytes may differ; verify saved proofs across pool sizes and retain commitment/value/configuration checks.

### Witness and wire census

See `research/step42176-witness-census/README.md` for the test-only forward census
and saved-proof field accounting. Use a manager-approved machine and existing
fixture archives; do not publish raw witnesses, weights or captured input.
Only aggregate tables are checked in. Model/Graph private wire inspection stays
in their owning unit-test modules, using standard child modules. Production
builds do not expose the census interfaces. Do not combine overlapping storage
simulations or infer that equal sampled values permit shared proof identities.

### Layout archive changes

Use the Core shared-layout type for immutable PCS layouts. Keep canonical
serialization outside the explicit archive scope: do not use archive IDs as
transcript messages or physical root keys. Model proof v35 serializes one layout
dictionary; Graph owns adaptation of embedded Graph wire blobs. Add round-trip,
version rejection, malformed-reference and canonical-byte preservation tests when
changing either codec. Historical v34 reading is research-only. Use actual saved
file sizes and disjoint byte accounting; dictionary bytes belong to Other.

### Selecting a range representation

Use Core `range::strategy::Strategy` in the owning frozen instance configuration.
Compare real native-domain sizes before choosing Bits or Chunks16. Preserve the
exact signed-offset interval and partial top chunk. If a consumer needs bits,
reuse the retained authenticated chunk instead of registering a second sign or
endpoint decomposition. Virtual range results are evaluation obligations, not
terminal checks: pass them through the existing Claim Merge/producer closure.
Use matching logical source bindings in forward registration and proving;
never merge unrelated logical sources just because their sampled bytes match.
Small row-domain relations may remain cheaper with Bits. Measure global setup,
seal and Opening as well as local relation time; do not add nested timers.

### Transport-only proof changes

Keep canonical in-memory encodings separate from explicitly scoped archive
codecs. A new Model archive version must reject old envelopes rather than guess
formats. Reconstruct every field exactly, validate references and preserve opaque
fallbacks for supported generic identities. Test canonical byte equality before
and after archive round trips, malformed references, independent replay and exact
byte totals. Record reclassification separately from storage reduction. Saved
proofs stay on the authorized evidence machine; publish aggregate measurements,
hashes and reproduction instructions, not large witness or weight files.

## Lifecycle, tests and research organization

Keep a single formal Model implementation with private modules by responsibility;
do not split by milestone or duplicate operator mathematics in a Model. Move
research/legacy readers and statistics behind the existing explicit feature and
out of lifecycle methods without changing archive or protocol identifiers.
Full-model fixture tests should name their model purpose rather than a historical
runtime token count. Record old-to-new command mappings and retain pinned
historical evidence. Shared offline numerical/fixture/benchmark utilities belong
in research/common, never a production export. Compare old saved proofs with the
new verifier for organization-only changes; keep numeric research results and
production acceptance in separate reports/commits.

For offline numerical research, reuse `research/common` directly for loading,
wide integer arithmetic, fixed datasets and metrics. Stage-specific transforms
and configurations stay in their experiment directory. Preserve old commands
with thin compatibility imports and retain historical source pins. Keep stage
results in the research index, not the formal architecture specification.
