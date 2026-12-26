# sat-walksat-indexed

A drop-in inference candidate for the existing SAT task and 8-byte WalkSAT
weights. The search, seed, unsatisfied-clause selection, noise, tie-break and
output contract are unchanged. A per-instance occurrence index maps a variable
to its original literal positions. Both the break-count scan and assignment
update visit only those positions; ordering and duplicate/signed occurrences
are preserved. This uses extra transient memory, not extra trained parameters.

See `experiments/sat_occurrence/README.md` for exact-output checks, solver work
counts, local timings, and limits. This is not a new SAT algorithm and has not
been scored by the production runner.
