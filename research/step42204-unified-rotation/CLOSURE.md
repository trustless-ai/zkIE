# Delivery and resource closure

- Branch: `step4220-rotated-layernorm`; PR58 remains Draft, no merge.
- Base: `727de8f59c93649543149fb1b3ae52a0dadc50cb`.
- Numerical source: `d51b601d9113de90a2ea6f807f6743960531b3cd`.
- Final postprocessing, capacity, tests and head microbenchmark source:
  `53070bfcdedc820debfb8423cf1f7606d8e75325`.
- Final delivery commit adds aggregate evidence and documentation; use these
  execution pins rather than relabeling runs with the later delivery SHA.
- All four workers exit0, post.complete present, 77 final research tests passed;
  all public compressed and uncompressed CSV SHA256/byte counts verified locally.
- No proofs, production Rust changes, default changes or formal Model acceptance.
  Standard H leaves actual Q/K/V target violations and unresolved static bounds.
- Lease `zkie-step42204-20261230`: GRANT 2026-12-30T21:40:32+08:00;
  manager **RELEASED** 2026-12-31T00:36:25+08:00. Manager confirmed no remaining
  task processes and clean isolated worktree. No further machine work requested.
- Authoritative record `/data/coord/usage.log`; preserved task-only release text
  in `results/manager-release.txt`. Existing archives and other work untouched.
- Internal evidence `/data/zkie/zkie-step42204-evidence`; numerical source checkout
  `/data/zkie/zkie-step42204-unified-rotation`. Weights/full arrays remain internal.
- Public aggregates have `csv-manifest.json`, execution/config/fixture pins and
  `SHA256SUMS`. Reproduction commands: `REPRODUCE.md`.

Directory review: only Research and documentation change. Shared helpers are
under research/common, historical wrappers preserve entrypoints and reports;
workspace stage notes relocated verbatim to ARCHIVE-NOTES and research index.
Gist v1.6 revision ceb8faa8eecbc0fbde793c76d349c18a414be54a remains unchanged.
No new normative architecture decision is adopted. Await Jimmy Review.
