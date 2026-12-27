# SAT: preserve computation, remove irrelevant scans

Source: main `4cee43d41d5934576843598887b9edd2e82d5c83`, existing
`runner/candidates/sat-walksat`, `tasks/sat/card.json`,
`tasks/sat/check.py`, and the generator in `tasks/build.py`.
This is an exploratory engineering equivalence/performance comparison, not a
ledger test or a new queue direction. No test split was generated or accessed.

Question: can the two per-flip global literal scans skip all occurrences of
unrelated variables without affecting the search? The transformation uses a
standard compressed occurrence list, not a research novelty claim. For each
variable, the list is exactly the subsequence of original literal positions
that the old loops would process, in the same order. Break counts, update
order (even repeated or opposite-sign literals), true-literal counts, and
tie-breaks are preserved, and no RNG call changes. By induction from the
identical initial assignment and RNG state, the selected flips and solver
output should match. Acceptance here requires exact byte outputs and
matching instrumented trajectory fingerprints and flip counts, checker scores,
and less work in the targeted loops; timing is corroborating evidence.

Run from repository root:
```sh
python experiments/sat_occurrence/measure.py --root . --out /tmp/sat-occ
```
The script extracts only the pinned SAT generator function (no task-builder
test invocation), verifies all four train/dev input/key SHA-256 hashes against
the task card, compiles both sources, uses the existing fixed weights
(noise 500/1000, max 200000 flips), and invokes the actual SAT checker.
It also tests 204 separate budget-limited synthetic stress instances
(seed 89231; 1000 flips to bound the stress case), including repeated literals,
opposite signs, unconstrained variables, m=0, and contradictory instances.
Malformed inputs exercise five cases; N=0 requires no input file. Formal
test seed 103 is not used. See result.json for all digests and timings.

| Split | Cases | Solved by both | Baseline visits | Indexed visits | Flips (both) |
|---|---:|---:|---:|---:|---:|
| train | 100 | 100 | 30,518,460 | 662,192 | 19,489 |
| dev | 200 | 200 | 56,347,830 | 1,215,766 | 35,774 |
| independently constructed stress | 204 | 142 | 31,563,759 | 6,954,583 | 65,129 |

All 504 output assignments are byte-identical; per-instance fingerprints of
the sequence (chosen variable, updated unsatisfied-clause count, new bit)
also match. Fingerprints are not a formal proof; output equality is exact.
All assigned outputs are well formed according to the existing checker.
The stress success rate is not a claim that all stress instances are satisfiable.
The dev reduction is 97.84% of visits in the **two targeted per-flip loops**,
not of all operations. Index construction, clause search, input/output and
other work are excluded. Index construction itself is two literal passes
plus a variable-prefix pass per instance.

Uninstrumented process-wall timing on this sandbox (AMD EPYC 9V74 reported by
/proc/cpuinfo, x86_64 Debian 13, cc 14.2.0 -O2; NumPy 2.3.5): seven runs per
binary, alternating order, consuming the same 200 dev records and checking
output every run. Median 58.92 ms baseline vs 13.20 ms indexed, 4.46x faster
in this local comparison. Unisolated host, short processes; not a calibrated
energy, peak RSS, production throughput, or universal speed claim.
Both executables were 16,736 bytes locally, weights 8 bytes unchanged.
For the task's n=50, m=210, the occurrence allocation is 630 four-byte ints
(2520 B) plus two fixed stack arrays of 257 and 256 ints (2052 B); total
additional explicitly allocated array storage 4572 B, excluding allocator
overhead/stack padding. It is transient per instance; this may be a bad
trade on a severely memory-constrained environment or short/small instances.

The existing solver is copied as a distinct candidate so it can be compared
without replacing the incumbent. Long-term adoption should avoid needless
duplicate maintenance. Neither the solver's global clause selection scan nor
its heuristics were changed. No score gain on this already-saturated dev
task, no exactness claim over an unbounded input universe beyond the
subsequence argument, no runner/CI validation, no production adoption.
