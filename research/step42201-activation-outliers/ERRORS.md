# Reversible engineering issues

- Initial bundle `ea9e085..79a31899` could not fetch into the released .20
  checkout at `e3f4df03`: `Repository lacks these prerequisite commits:
  ea9e0856093fdac2116d59186f53555d60f18b09`. Rebuilt the bundle from the actual
  remote ancestor, preserving the old checkout and creating an isolated worktree.
- Character-level mock tokenizer caused duplicate truncated short test sequences.
  The real pinned tokenizer produced300 distinct bases. The test mock now uses
  deterministic word hashes; multilingual templates also carry an explicit case
  number/topic prefix. Uniqueness assertions remain; no duplicate is counted.
- `/usr/bin/time: No such file or directory` prevented the first four-worker
  launcher from starting. Those failure logs are retained internally. Removed
  the unavailable wrapper; the same numeric commands then started. No result
  from that failed launcher is counted. Case wall times are measured in Python;
  no peak-memory figure is inferred from the missing utility.
- Fixed a closing-parenthesis syntax error in the new postprocessor before it
  was executed. This did not touch the frozen numeric runner or saved outputs.
