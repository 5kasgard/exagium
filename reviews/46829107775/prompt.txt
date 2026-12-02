You review a proposed work item for an open project that measures AI/ML parts under one task contract (inputs and
outputs as records, a checker per task) and is adding its first proof tasks: miniF2F's Metamath statements already
check (486 of 488 well-formed against a pinned set.mm, verified in about 0.6 s per full library check).

Answer KEEP, DEFER, MERGE (name what with) or CUT, with one sentence of reason grounded in evidence or a stated
assumption. Do not guess who proposed it. Say if a cheaper test would answer the same question. Do not claim any
test result that is not stated here.

Item. Add more proof systems as "arms", one at a time, each only after a cost test: on CI, install the system and a
pinned miniF2F version for it (Lean 4 with Mathlib, then Isabelle, then HOL Light; these share miniF2F's statements),
and record setup minutes cold and cached, cache bytes, statements that check per split, and seconds per statement.
Rule: a system becomes an arm if a cached run is ready in at most 10 minutes and at least 200 of a split's 244
statements check. What each system is cheap at (fast checking, computation inside proofs, automation of routine
steps) is then tested by a separate rule, not assumed. Systems with no miniF2F version (Rocq, Agda, Mizar, Idris)
wait for a benchmark that covers them.
