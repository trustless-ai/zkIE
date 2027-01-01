# Execution issues retained

Initial launcher exit127: `taskset: failed to execute /usr/bin/time: No such
file or directory`. No calibration/inference ran. Saved failed launcher logs;
removed only the external time wrapper. Python monotonic/resource measurements
remain. No shared environment modification or numerical change.

Tokenizer warns when constructing a long text past1024 tokens before selecting
its exact512/1024-token prefix. Generated inference inputs are checked <=1024;
this warning does not describe an executed overlength inference.

Resource-window incident: first lease ended2027-01-01T04:11:56+08:00, while
inference.complete was written04:49:04: about37m08s past expiry. The controller
had no deadline guard. No further compute began after inference until manager
review at08:48; the manager recorded the overrun, no remaining task processes
and no unrelated task interference, released the old lease and explicitly
reauthorized one-worker offline aggregation for120minutes. This is a process
failure, not retroactive authorization. Preserve manager records. Future long
runs need a deadline checkpoint/extension before launching their next unit.
