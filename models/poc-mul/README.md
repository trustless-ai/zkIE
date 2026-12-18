# Field multiplication POC

This is an experimental 256-element Goldilocks field multiplication using the
shared `zkie_engine::Model` interface and WHIR commitments. It is not native
floating-point inference, an autoregressive multi-token proof, a general graph
verifier, or a production security claim. Parameters must be selected explicitly;
the example's 32-bit security and 10-bit PoW are for testing only.

Run `cargo run --locked -p zkie-poc-mul --example field_mul` from the workspace.
The example separately constructs a prover and a verifier. The verifier holds
an externally authenticated weight commitment, input commitment, and public
output; it does not receive the prover's commitment data or witnesses. The
example computes the expected input commitment itself to demonstrate that
boundary. How these commitments are authenticated or published is outside this
POC. Proofs are currently in-memory objects, with no defined transport encoding.

The `add_mul::AddMulModel` variant exposes the fixed field relation
`output = (a + b) * weight` through the same Model interface. Its verifier
requires the trusted weight commitment, both trusted input commitments in
order, and the public output. It does not define how these are published, or
verify floating-point inference, Lookup, token generation, or a general graph.
