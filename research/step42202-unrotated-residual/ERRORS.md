# Ordinary research corrections

Initial runner6a389925 passed Q15 checks but its block11 Q14/13/12 caller omitted
`prob_bits=f`. Lower tables were therefore interpreted with Q15 downstream
scales. This was detected from a historical numbers1024 comparison before any
candidate was reported as final. All four **own** worker process groups were
terminated; no unrelated process was touched. Logs/partial results remain in
`/data/zkie/zkie-step42202-evidence/cases` and `worker-*.log` and are explicitly
invalid for Q14/13/12. Successful Q15 baselines are retained after rechecking
all12 hidden hashes, original logits, token identity and residual check records.

The corrected runner passes the instance precision and the shared block asserts
`table[-1]==2**prob_bits`. A synthetic full-block constant-V test checks all four
natural Projection scales and invariant dequantized/residual output; wrong
instance/table combinations are rejected. Final corrected results use a separate
`final-cases` directory. Only those candidates enter final aggregate tables.

During local static-analysis development, an overly loose negative ceil spelling
was corrected to `-ceil((target-1)/4096)=-113512` before final static publication.
An exact endpoint unit test now covers it. No production source was changed.
