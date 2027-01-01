# Workspace architecture

The dependency direction is Models → Engine → Graph → Core. Upper layers may call lower layers directly; reverse and circular dependencies are not permitted.

* `crates/zkie-core` contains the field and polynomial interfaces, PCS backend and reusable protocols. Protocol source is grouped under `protocols/arithmetic`, `division`, `range` and `lookup`; graph data binding and operator semantics stay outside Core.
* `crates/zkie-graph` defines graph topology, nodes, ports, edges, numeric contracts, claims, planning and the graph adapters for relations. `node/op_node/layer_norm` separates relation assembly, Compute, Prove and Verify. The generic plan runtime retains its existing internal adapter interfaces and closure rules. Graph describes dependencies; changing the Engine execution interface is outside this organization-only change.
* `crates/zkie-engine` supplies the `Model` contract, execution context and verifier, scheduler strategies, storage and metrics. It has no GPT-2-specific dispatch.
* `models` holds model configuration and graph composition. `gpt2-124m-block` composes LN, QKV, attention score, causal Softmax, Attention×V, head view and output projection, including a fixed-bucket publication entry. The separate integer reference and legacy graph comparison helpers are test-only. The reduced Block and arithmetic POC remain regression models.

The default OpNode represents a complete tensor mathematical operation. Split it only for a concrete scheduling, sharing, commitment or claim-reduction benefit. Each instance receives an explicit numeric configuration; compilation freezes effective values and binds them to its ProofDAGId. Range assumptions require enforced constraints.

Existing version identifiers and transcript domain labels are verification semantics, not cosmetic names. Dimension-specific historical adapters remain where their existing protocol version or layout requires them; they are not claims of arbitrary-shape support. Historical reports describe their recorded commits.

The complete tracked workspace file inventory for this revision is in [directory-tree.txt](directory-tree.txt). The [development guide](../development/guide.md) describes changes by layer.

## Rust module ownership

The module tree follows the files: Core owns its polynomial, transcript, PCS and grouped protocols; Node declares its own DataNode and OpNode modules; Plan calls their interfaces and does not load their source files by path. `node/op_node/layer_norm` exports `LayerNorm`; the GPT-2 Block exports `model::block::Gpt2Block`. Node, Port, Edge and terminal Claim definitions live in their respective modules. The four bounded integer witness computations reside in Core; graph-specific commitment, opening and Claim adapters remain in Graph.

The existing versioned proof serialization in `claim::serialization` still enumerates the proof variants, and the current planner still identifies committed-terminal kinds. Those existing coupling points are retained to preserve the wire format and execution behavior; removing them needs a separately designed interface change. Graph adapter proofs that rely on `GraphBoundary` also remain in Graph; only their graph-independent integer witness computations moved to Core. These limitations are not claims of a completed protocol redesign.

## Tensor protocols and execution resources

The reusable tensor relations, including repeated-prefix static binding, are grouped in `zkie-core/src/protocols/tensor/`. The reusable offset rescale relation and virtual quotient/bit-sharing variants belong to Core division/constant_floor/. Graph Rescale adapts it to node boundaries; Softmax retains only its nonpositive Score contract. Generic affine, product and range relations remain in Core. Historical graph adapters with current test or model dependencies are retained.

Engine `execution::resources` owns the generic shared worker pool. Core PCS runs Merkle commitment work and native WHIR PoW grinding in the supplied pool, while the Core Sumcheck and graph scheduler remain serial. Worker thread counts are not part of numeric configuration or proof identity. Physical PCS grouping policy is separately frozen and bound when it changes commitment layouts and proof encoding. The real model separates `config/{precision,execution}`, `graph/` specifications and `model/` lifecycle entry points. The formal real-model entry is `model/block.rs`; parameters are in `config/parameters.rs` and model-specific commitment binding is in `model/publication.rs`. Independent operator components remain available for targeted tests.

See [fixed tensor shapes and publication](tensor-shape.md) for the v1.5 shape authority, selection, static sharing and verifier lifecycle.

Native-dimension broadcasting and independently dimensioned lookup belong to Core tensor and lookup protocols. Graph binds native data, axes, public constants, masks and operator semantics; Engine holds verifier-owned bucket registration and execution resources. See tensor-shape.md for current publication rules.

The old all-bucket PublishedGraphs/ModelCommitment types were removed after a workspace reference audit; Engine retains StaticSetId and the verifier-owned ApprovedBuckets registry. Core tensor/axis_map.rs owns reusable axis mapping; tensor/broadcast.rs owns the broadcast protocol. Graph data_node/native_terminal.rs owns native terminal binding and op_node/broadcast owns the mapped broadcast operator. Separate bit-broadcast, broadcast-sum and repeated-prefix relations retain their distinct semantics and protocol labels.

## One Model per GPT-2 Block

The real GPT-2 Block has one production Model implementation, in model/block.rs. Block provides all model-level API types and holds one request-bound engine execution context. LayerNorm, projection, score and Softmax are internal components which compose graph and proof relations without nested Model implementations or nested stage execution contexts. Component-only regression uses the hidden component_test_support namespace and adapters defined under tests/common; these are not public Model entry points. Later operators extend the same Block and graph.

## Continuous claim reduction

Start with the requested output and route claims toward their producers. A
produced intermediate is virtual by default: one consumer passes its claim;
multiple consumers use the shared equality-polynomial, transcript-bound
random-linear merge and sumcheck, then route the merged claim through the
producer. Merging is not a terminal opening. Compute may retain intermediate
data for reuse without committing it. A commitment boundary is justified by
an authenticated terminal, a protocol requirement, absence of a producer, or
a measured concrete benefit; in every case the graph must close all claims and
preserve request and transcript binding.

For the GPT-2 Block, Attention×V and the Softmax row sum contribute probability
claims. The virtual probability claim reduces through the pointwise EXP/mask
relation; the original EXP lookup, mask and normalization obligations remain.
The standalone Softmax component test interface retains a committed output for
its own public output statement; the production Block uses the virtual route.

## Public tensors and virtual inputs

A public deterministic tensor is evaluated directly from its request-bound
shape, axis order and valid region. Static data uses authenticated reusable
commitments. Auxiliary witnesses A/B/C retain their declared commitments and
constraints. A produced intermediate routes its claims to its producer; range
proof input claims can join other consumer claims while the protocol-internal
bit tensors keep their required bindings. Core provides general virtual input
and public tensor relations, Graph defines the data rule and claim wiring,
Engine manages generic execution and resources, and Models compose the graph.
The current indexed lookup and bounded integer protocols retain the internal
commitment boundaries required by their implemented interfaces; see the
Step 4.2.5.2 design and measured report for concrete scope and limitations.

The output projection derives its static per-column numerical bounds from the
exact authenticated weight and bias values; these values and the bound are
frozen into the graph identity. The verifier authenticates the static roots.
The Q44 Context claim is reduced upstream without a Context commitment. A
committed rescale quotient is a protocol witness, routed through blocked
tensor views to the general Linear relation. Padded rows are zero in the
public output and excluded from valid-row evaluation.

### Shared public inputs and consumers

Consumers of the same input reference one DataNode and one frozen numeric
representation. If a request-bound input is public and the verifier can
evaluate it in the identical native layout and padding, its claims can be
closed directly at their respective points. No duplicate PCS commitment,
opening or artificial merge is needed. Nonpublic multi-consumer claims use
the existing same-polynomial merge and continue to the producer or bound
terminal. Distinct sources and repeated input positions remain distinct.
Exact scale alignment and bounds are frozen and checked independently of
sample observations.

## Tensor operator instances and bounded implementations

A mathematical tensor operator should use a shared OpNode implementation. Each
model instance supplies an independently frozen precision, shape and numeric
contract. Graph compilation selects an available direct or limb implementation
from the enforced ranges, and rejects unsupported configurations. Numerical
semantics that differ between instances or from an older operator must be
reported and bound to the graph identity; sharing an interface does not imply
identical output. Core supplies reusable relations, Graph owns the operator and
claim wiring, Engine owns general execution, and Models compose instances.

### LayerNorm A and conversion

The Block composes one configured Tensor LayerNorm implementation for LN1 and LN2. LN2 uses a separate configured Rescale with a half-scale offset (nearest, ties toward positive infinity); LN normalization/affine retain Floor. Its quotient is virtual: LayerNorm consumers and the quotient range claim are merged and reduced to the residual producer. Public LN1 input claims close by direct evaluation. Necessary auxiliary, remainder and protocol witness commitments remain. The enclosing graph must close every deferred claim; a local relation verifier does not constitute closure. See [the measured report](../../research/step428-final/REPORT.md).


## Placement of reusable components

Each production tensor OpNode owns a directory and its mathematical relations.
Graph-wide DataNode, commitment, opening and Claim adapters belong in
`node/data_node`; protocol-independent graph planning belongs in `plan`.
The reusable configured Floor/half-offset conversion is in `node/op_node/rescale`, not in
Linear. Public lookup mathematics that does not use graph objects is in
Core. Dimension-specific adapters and the live LayerNorm range adapter remain
available: their names do not imply arbitrary-size protocol support.

The real model uses `graph/builder.rs` for common model graph wiring,
`graph/layer_norm.rs` for LN instances and `graph/qkv.rs` for QKV topology.
`model/layer_norm/proof.rs` owns the internal component proof routing; component
tests live under their corresponding model directories. The research-only
historical Softmax relation is retained alongside its regression test.
The reduced `gpt2-block` and `poc-arithmetic` crates are regression models;
`gpt2-124m-block` is the real-data model. See the [research index](../../research/README.md).


The real Block currently extends through LN2 A and first MLP Linear.
model/mlp.rs composes the existing Graph Linear direct relation;
model/linear.rs shares static commitment storage, and graph/linear.rs provides
configured wiring. Shape and precision remain instance data. No MLP-specific
Core protocol or Engine dispatch is introduced. LN2 stays virtual, and
Q24 [T,3072] public output is the current initial Claim source.


### Configured GELU

Core protocols/division/constant_floor composes the existing integer range,
affine and product relations for configured signed constant shifts. The formal
GELU grid uses half-offset Floor (ties toward positive infinity). It returns
a pending numerator evaluation; Graph/model routing must close that evaluation.
Graph node/op_node/gelu/tensor organizes the configured activation, constrained
tail selection, native static table and heterogeneous Lookup. Model graph/gelu
binds ports, shapes, the approved table and frozen configuration; model/gelu
composes feature chunks and the existing c_fc producer. Engine has no GELU case.
The real Block remains the only Model entry. Research step4210-gelu contains
the numerical reference, table rounding certificate and measurements.

### GELU symmetric correction
The formal Tensor GELU instance uses its frozen even-correction variant.
Core range bit slices authenticate existing range bit planes; Graph combines
configured requantization, sign reuse, exact bounded saturation and native indexed lookup.
The model binds the approved table and precision; Engine remains generic.
See research/step42101-gelu-symmetry for measured costs and configuration limits.


## MLP projection instances
The real Block's two MLP projections use the same internal Linear composition
and Graph Linear/Direct Claim implementation, with explicit instance precision,
shape, input contract, padding row and input chunk layout. Native backend
capacity is derived from row and input dimensions. Core's affine evaluation
adapter can authenticate native columns at a downstream evaluation point;
Graph GELU organizes its use, Engine reduces same-source consumer claims, and
the Block composes the instances. No intermediate GELU/Linear output PCS is
introduced. The model publication binds both projections' static parameters
and the compiled graph; that stage published Q26 mlp.c_proj. The current complete Block publishes Q12 after the shared second residual and configured rescale relations.

## Unified dynamic rescale
The real Block uses Core's frozen x+b=2^s q+r relation: Floor has b=0;
nearest-up has b=2^(s-1), with signed ties toward positive infinity.
Graph Rescale is the standalone conversion node. Tensor operators invoke
the same Core relation internally rather than mechanically expanding the DAG.
Mathematical mean/root/inverse floor division and static table/weight rounding
are separate semantics. Identity/upscale is exact affine reduction, with
authenticated producer bounds and no added conversion range proof.
A quotient's authenticated bit tensors may be reused for sign consumers;
every virtual range/consumer claim must still close upstream. See
../../research/step4213-unified-rescale/MATHEMATICS.md and ARCHIVE.md.


## Single Block ownership and numerical interface (Step 4.2.14)
The Block owns LN1, QKV, Score and Softmax local states separately, just as it
owns the later operators. Borrowed model-composition views connect those states
for request execution; they neither own nor recreate upstream operators.
Construction bundles are consumed at Block initialization. Standalone stage
adapters remain behind component-test-support and are not Model entry points.
Block-level timings belong to Block, not to Softmax. Verification construction
does not rebuild the QKV/LN subtree repeatedly.

Rounding belongs to each model instance: LN normalization and Gamma-product
conversions use Floor; shared input, final MLP, Softmax-grid and GELU-grid
conversions use nearest ties toward positive infinity. Core Rounding derives
the offset once; Graph consumes explicit configuration. Mathematical Floor
(mean/root/inverse) and static table quantization stay separate. Model definition
v9, node parameters, compiled DAG and request binding cover the effective policies.
No implicit operator-type or global rounding override is introduced.

The Rescale configured adapter borrows quotient/remainder slices from its single
Core Witness owner. LN2 no longer also stores a reordered remainder copy.
Graph rescale/relation.rs is the binding adapter; its protocol identifiers are
unchanged by the file move. Historical research nearest-even is under
zkie-graph/src/research/nearest_even.rs because reduced-model regression nodes
still use its different tie semantics. The production Block does not call it.

ModelParameters includes an explicit layer_index and caller-supplied per-instance
weights/configuration. This does not run multiple layers. Q12 output scale alone
does not establish compatibility with the next layer: compare the authenticated
producer interval with the consumer interval, separately from sampled outputs.
Gpt2Block::io_contract exposes the existing bounds without adding clamps.


### Historical arithmetic feature
`zkie-graph/legacy-research` gates the old fixed-Q8 GELU/EXP and nearest-even
research implementations and their construction APIs. Reduced regression models
explicitly enable it; the production 124M model does not. All-feature Workspace
tests preserve historical coverage. Wire enum slots remain stable through
uninhabited disabled payloads; disabled legacy proofs cannot be constructed or
decoded. General signed field conversions live in Graph node support, not GELU.

### Step 4.2.15 reusable components

Core arithmetic positive_part proves the positive/negative parts of an authenticated bounded source plus a public offset, retaining both ranges and the zero-product relation. Pointwise product supports a statement-bound constant offset on one full-domain input without a shifted-copy commitment. Graph adapters supply and discharge source bounds and claim bindings. Immutable PCS prover data is shared between callers; each consuming backend opening still receives owned data. This does not introduce batched PCS or change execution parallelism.

GELU range layout derives from authenticated instance input bounds and encodes every aligned bit, including the sign. EXP support is an explicit model instance parameter. Shortening a published table requires an exact zero prefix including the new endpoint and identical retained entries; other precisions retain a supported range. Table contents, support and relation versions remain identity-bound. Optional Engine claim diagnostics are test-feature-only. Research comparison programs remain under research, not production exports.

### Configured attention operand contracts

Q/K signed range width is an explicit model instance parameter, independent of Q24/Q51 scale. The Score contract is derived from the configured Q/K ranges and checked MatMul inner dimension; the same frozen bound is used by Softmax. Authenticated Q/K ranges and the exact MatMul relation establish that contract without a separate Score range proof. Core range chunks preserve native input domains above20 variables using individual bit planes; this is a capacity rule, not a security setting. Configuration and relation versions bind the changed proof path.

## LayerNorm native-row relations

The Tensor LayerNorm organizes feature reductions and row arithmetic internally.
For supported row PCS sizes, mean/division/sqrt relations use the native token
domain. Row-sum and broadcast claim mappings connect them to original feature
producers without committing expanded statistics. Returned claims remain
obligations of the parent model. T16 uses the validated feature-domain fallback
because PCS requires at least 32 lanes. Shape selection does not change numeric
semantics. Research comparisons remain under research/step4216-single-block.

### Explicit WHIR experiment parameters

The real model already owns explicit ModelParameters.security/pow fields, bound to definition/DAG/publication identities. Derived Core PCS domains inherit them and the shared execution resources. Research-only constructor diagnostics and the real-model test fixture support fixed-parameter execution/replay comparisons; they do not select a different backend, change operator relations, or certify end-to-end security. See research/step4216-whir-parameters for actual acceptance and performance results.


### Wide Score and tagged clipped rescale

The Score interval is derived from the frozen Q/K operand bounds and checked
MatMul dimensions. The Softmax instance separately freezes the C upper margin.
Core composes a native row bounded-limb relation, row-to-tensor high-limb
binding and a wide clipped-rescale relation. Its masked-score claim remains
pending until Graph routes it through the public mask to the Score producer.
A tagged heterogeneous Lookup authenticates the valid table prefix and the
endpoint flag; a backend- and request-bound receipt is required before the
wide relation returns its claim. The endpoint check reuses the existing
remainder range bit plane. Other callers of the original untagged Lookup must
continue to constrain indices and padding themselves. See
research/step4216-natural-score/MATHEMATICS.md for the exact premises and
remaining validation status.

The joint Softmax chunk experiment is isolated in
`research/step4216-softmax-joint-chunks/`; its cost probe is not a production
Lookup or a complete replacement for the existing authenticated relation.

The clipped rescale protocol, wide adapter, and endpoint guard live together under Core division/clipped_rescale/. Historical Softmax lookup and requantize fixtures are test support; the production path uses the wide lookup. The Graph affine and product adapters select the original 256/512 protocol versions by domain. The model execution configuration defaults to 64 shared PCS workers and remains configurable independently of numerical identity.

## Request-scoped PCS Engine (Step 4.2.17)

Engine `pcs/registry.rs` owns logical polynomial registration, immutable sealing,
source conflicts and explicit obligations; `pcs/runtime.rs` collects the existing
relation contexts' transcript-bound evaluation requests. Core `pcs/whir/batch.rs` adapts native
Plonky3 0.7 prescribed-point stacking and `deferred.rs` provides the narrow
runtime callback. Graph never imports Engine. The existing Node signatures and
serial graph schedule are unchanged.

The original Step4.2.17 path materialized openings at append/challenge and
serialization barriers. Step4.2.17.1 replaces those opaque messages with complete,
versioned evaluation receipts before the same dependent challenges. Native
opening authentication completes at request finalization. The verifier rebuilds
every expected obligation before accepting the batch list. Separate published
roots are never combined afterwards. Already-ready tables use deterministic
groups bounded by the explicit PcsConfig, default2^20 field elements; larger native
tables remain single. Physical PCS parameters are validated for each group.
This is a versioned layout policy, not a Tensor numerical-shape change.

Virtual-input Range bindings can identify reusable logical bit sources. Existing
committed-input Range bindings are not assumed to identify a unique source and
remain separate ready groups. Published static roots and immutable ProverData
remain in their authenticated model commitment handles; their opening requests
use the same Engine batch finalization. This implementation does not yet migrate
every historical Core call site to a graph-defined logical ID. It does not claim
content-based deduplication or global single-root stacking. Explicit registry
identities support static namespaces as well as request-scoped dynamic ones.

Backend/ProverData sharing uses Arc, and committed registry source buffers are
released. Native WHIR consumes data: a remaining shared owner requires an actual
clone, measured separately. Deferred opening keeps some data live longer; report
peak memory as well as reduced call counts. Virtual producer merges remain where
they route upstream obligations. The new proof wrapper and model/DAG version are
explicit; old proof bytes require the prior verifier. Independent bucket
publication remains the accepted policy despite inherited cross-bucket wording.

## Step 4.2.17.1 bound opening receipts

Engine owns request-wide collection of authenticated opening obligations. Core
contexts bind complete versioned evaluation receipts at the existing opening
event, before later challenges or subproof serialization. Verifier rebuilds the
expected statements; native batches must authenticate the complete ledger before
Model acceptance. This changes transcript/wire versions, not integer relations.
See research/step42171-global-pcs/DESIGN.md for scope and review boundaries.

PcsConfig.max_stacked_variables is an instance-owned physical grouping limit.
Native tensors larger than the limit remain intact. Already-published roots are
never retroactively combined. Ready named Range and LogUp witnesses use canonical
protocol sources and frozen representations; equal bytes do not identify sources.
Synchronous legacy commit deadlines still limit cross-call commitment stacking.
Static authenticated model handles remain reusable and separate from dynamic
request witnesses. Virtual producer claims retain their existing reductions.


## Step 4.2.17.2 global ready catalogue

The production Block now registers challenge-independent dynamic witnesses from
its existing forward trace before reverse claims. Engine `pcs/collection.rs`
seals cross-operator groups under the frozen physical policy. Core
`pcs/witness.rs` supplies generic integer-column/range preparation; Graph owns
role identities and relation composition. Static weights, biases and lookup
parameters have a separate publication-scoped catalogue with shared native views.
Independent bucket publication remains unchanged.

Core `protocols/lookup/fraction_tree.rs` and `lookup/logup_indexed/gkr.rs` implement
native-domain virtual fraction trees; no inverse or intermediate GKR polynomial
is independently committed. The existing receipt ledger authenticates all final
native batch openings. Manifest and relation roots are bound before dependent
challenges. Later challenge-independent sources are diagnostic failures of the
intended full Block collection, not a claim of one universal global root.

This supersedes the earlier 4.2.17/4.2.17.1 production-path collection limitation,
while retaining their historical reports. Standalone historical adapters may
still use local commitment contexts. Details and measured scope are recorded in
`research/step42172-logup-global/GLOBAL-COLLECTION.md` and its report.

## Step 4.2.17.3 capacity admission

The physical stacking cap is an instance grouping policy, not an artificial26-variable limit or an allocation request. Engine checks addressable sizes; Core validates each actual group's WHIR parameters and FFT domain. Backend::parameter_capacity shares the constructor's checks without allocating FFT tables. Machine-memory admission belongs to execution/research policy, not numerical semantics. Native larger tables remain intact. Published static and request-local dynamic roots remain separate.

Canonical physical-root keys are derived from validated parameters, shapes and roots without constructing a temporary backend/FFT. Encoding remains identical. Request instrumentation records actual native opening groups by current-manifest versus external publication scope; seal count, logical requests and physical roots are distinct metrics. No new Node interface, commitment protocol, operator parallelism or default cap change is introduced. See research/step42173-stacking-capacity/REPORT.md for actual90/17 limits and measurements.

## Step 4.2.17.4 PCS grinding isolation

The pinned native Challenger uses the existing PCS-specific Rayon compatibility package, as Merkle already does. Registry p3-maybe-rayon remains serial: Cargo feature unification must not enable Sumcheck, GKR, operator or DAG parallelism. Engine owns and shares the pool; Core delegates native grinding and verification without a new search implementation. Worker count remains outside numerical/proof identity. Different valid PoW witnesses may change proof bytes and later transcript challenges; roots, integer semantics and verification obligations remain fixed. Test cross-pool verification, not byte equality between independently generated proofs. Research stores exact constructor fields, resource admission, samples and full-model evidence; target security configuration is not an asserted whole-system security level.

## Proof file format isolation (Step 4.2.17.5 candidate)

Production Opening decoding rejects legacy deferred Receipt payloads. Graph
proof files use dedicated version 11 (version 10 remains historical WideFloor);
the Block file envelope is v34-isolated-opening-format. Explicit research-only
archive readers retain Graph v1–10 and Model v32 contracts; enabling research
features does not relax the production reader. This is a format admission change,
not completion of the candidate's outstanding binding review or full acceptance.
See `research/step42175-opening-receipts/FORMAT-COMPATIBILITY.md`.

## Read-only research measurement

The Step 4.2.17.6 census is compiled only as unit tests with
`research-test-hooks`. Its observer consumes the existing forward-registration
calls without sealing or proving. Saved Model and Graph wire objects are read
by their current decoders; field accounting and offline storage simulations
live in test modules and `research/step42176-witness-census/`. These measurements
add no production API, registry policy or serialization format. Content equality
is not logical polynomial identity, and an offline byte estimate is not a
replacement proof or an assertion of verification equivalence.

## Shared layouts and proof archive v35

Core `pcs/whir/layout.rs` owns immutable shared `SharedLayout` values. Cloning a
Commitment View or Root shares its layout allocation. Ordinary serde encoding is
unchanged: transcript inputs, physical keys and published commitments retain the
canonical full layout. Only an explicitly scoped proof archive uses u32 layout
indices. The archive contains one dictionary for the entire model, including
nested Graph blobs. Core rejects invalid, duplicate and unused dictionary entries,
invalid references and trailing bytes. Graph `claim/layout_archive.rs` adapts its
opaque proof blobs; Models only selects the versioned outer envelope.

The Model v35 envelope is distinct from archived v34. Nested transport Graph
blobs use v12; their in-memory canonical form remains v11. Decoding reconstructs
that canonical form before ordinary verification. v34 is available only through
an explicit research reader, not a production fallback. This is a storage-format
change, not a claim that the separate human binding Review has concluded.

## Scoped chunk range implementation (Step 4.2.17.8)

Core `protocols/range/chunked.rs` composes the existing tagged heterogeneous
LogUp GKR and affine reconstruction for fixed-width unsigned offset chunks.
The highest partial chunk uses the exact valid prefix; the remainder's highest
chunk can retain a bit range for the existing endpoint bit projection. Core
checks the public identity table's evaluation and retains its PCS obligation.
Graph's wide clipped-rescale relation selects bits or chunks from its frozen
instance configuration. Models bind `softmax_range_chunk_bits` to definition,
Node configuration and DAG. No Engine scheduling or Node interface changes.
The selected Softmax instance uses 16-bit chunks only for its remainder and
tail-low ranges; other operators retain their existing range implementation.
The public identity table is registered once per request by its logical source
and shared by these ranges; this is not a new publication-level table cache.

Model wire v36 identifies the new range-proof variant and retains the v35
layout dictionary. v34/v35 saved full-model proofs require their pinned original
reader (v35 checkpoint c1dca479); they are not accepted at the v36 Model entry.
Canonical encodings and transcript obligations inside unchanged protocols are
retained; new range configuration and relations have distinct bindings.
Historical codec-only reproduction remains documented under step42177-layout.

### Configured range representations (Step 4.2.17.9)

Core `protocols/range/strategy.rs` selects the existing bit or 16-bit chunk composition for an exact offset interval. GELU freezes that selection in its instance config and graph identity. The rescale shared-quotient path retains the top chunk's authenticated bits for the existing sign projection; no second sign decomposition is created. Range tables share an identified request-level table across consumers. Publication-level caching remains a separate lifecycle decision. Research component drivers stay outside production exports.

### General range selection (Step 4.2.17.10)

The .8 scope above describes its historical integration. Current instances also
select the same Core range strategy for Q/K/V and large LayerNorm/Rescale
columns. Core returns a virtual affine reconstruction claim when the original
input is uncommitted; Graph closes it through the existing producer and Merge
path. Chunk reconstruction does not require a new original-input commitment.
Small native-row mean, square-root and division relations keep Bits. GELU keeps
the authenticated high-chunk sign bits; Softmax keeps its endpoint bits.

Selection is explicit in existing instance configuration and bound by model,
Node and proof configuration. Exact minimum/width, highest partial prefix and
rounding are independent of the representation. The request-scoped public range
table is reused across operators, retaining its evaluation/PCS obligations.
There is no new static-publication protocol. Model wire v38 and Graph canonical
v13/archive-v14 isolate the changed range enum; historical proofs use their
pinned readers. The layout dictionary, one dynamic seal and global openings
remain in place. Component experiments live in Research, not production exports.

### Manifest transport dictionary (Step 4.2.17.11)

Model archive v39 scopes an Engine-owned manifest codec. Namespace/binding,
slot, backend and source byte strings are dictionary entries; exact shared
prefixes are losslessly encoded. Lowercase digest owners use 32 bytes. Native
representations reconstruct their original tuple bytes from source/backend
references and the existing root layout. Other representations remain opaque.
Only matching global-ready event strings are reconstructed; custom events remain
explicit. No logical polynomial is merged by content.

Core's archive-only Commitment codec references exact Views already present in
the decoded manifest, including repeated public identity-table Views. Unmapped
commitments remain explicit. Invalid/forward references are rejected. Ordinary
canonical serialization, transcript messages, roots, IDs and relation protocols
are unchanged; the Model envelope owns this transport context. Nested Graph
archive v14 is interpreted only within that enclosing archive context; its
canonical v13 representation is restored before verification. The production
Model reader admits v39 only; explicit research reads v38 for codec comparison.

The research byte counter uses Graph's archive version constant, and measures
disjoint categories including nested LayerNorm proofs. A reclassification of
existing bytes is reported separately from actual transport savings. Historical
reports and pinned readers remain reproducible. This is not completion of the
outstanding human binding Review.

## Model component responsibility boundaries

`model::block::Gpt2Block` remains the sole real-model lifecycle entry. Its private
submodules separate types, construction, commitment, computation, proving,
verification, publication and serialization according to actual responsibility.
Feature-gated archival/statistical helpers live separately from lifecycle code;
source organization does not change v39 encoding, model identity or Transcript.
Graph continues to own reusable operators, Core their generic protocols, Engine
request/PCS orchestration and Models instance composition. No new scheduler or
parallel operator execution is introduced.

Whole-Block integration tests use `full_block_model` with fixture/lifecycle/
replay/contract modules; historical Softmax component tests use
`legacy_softmax_model`. Names do not encode a token count selected at runtime.
Shared independent numeric and benchmark launch utilities live in
`research/common`, outside production exports. Historical reports retain their
source pins; current compatibility imports and the Step 4.2.19 entry-point map
explain relocation without rewriting old evidence. Reduced POC models remain
small Engine/Graph regression cases, not alternate production GPT-2 APIs.

## Research organization

Shared numerical kernels, checkpoint loading, fixed datasets, quantization,
metrics and width statistics belong in `research/common/`. Stage directories
contain their own candidate transforms, frozen configuration, tests and results,
and import common modules directly. Compatibility wrappers retain historical
entry points; historical source pins and reports are not rewritten.

Research utilities are not imported by production Rust or exported as Model or
OpNode APIs. Wide integer references must reject or record capacity failures,
never clip or silently wrap. Sample extrema and offline estimates do not amend
production numeric contracts. Raw weights and large traces stay in the approved
evidence store; published aggregates include hashes and reproduction commands.

Stage histories, conclusions and evidence links are indexed in
[`research/README.md`](../../research/README.md), rather than accumulated here.
