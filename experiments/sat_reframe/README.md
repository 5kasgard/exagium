# SAT constraint reformulation: exact, smaller in dimensions, not cheaper
Different task kind from the previous four label tasks. Fixed rule in RULE.md. Standard bounded Boolean variable elimination via resolution, not a novelty claim. Same deterministic DPLL on original normalized CNF and transformed CNF. Only pinned dev seed 102 generated; exact input and empty verified key digests match card. No training or sealed test generation, no model calls, no official guarded measurement, no comparison claim against existing WalkSAT or proposer.
Exact transform: if eliminating x, clauses containing x or not-x removed, non-tautological pairwise resolvents retained (alongside unaffected clauses). Truth-equivalence of projection follows resolution; back-substitution satisfies old removed clauses in reverse. Tested all assignments of 200 deterministic 6-variable synthetic CNFs including SAT/UNSAT, exact projection and witness reconstruction. DPLL unknown if node safety cap reached, never mislabel unknown as UNSAT. All 200 actual dev instances produce feasible verified assignments independently by pinned checker in both arms, zero malformed/unknown/unsat. Exact input rows and outputs retained in compressed bundle.

| Metric | Direct | Eliminate + solve |
|---|---:|---:|
| Solved (original checker) | 200/200 | 200/200 |
| Mean surviving variable mask size | 50 | 48.15 |
| Mean normalized clauses | 209.845 | 206.425 |
| Mean literals | 629.535 | 630.030 |
| DPLL search nodes | 4166 | 4383 |
| DPLL clause scans | 4397344 | 4419472 |
| Preprocess rounds / formula scans | — | 370 / 5750385 |
| Preprocess candidate/resolvent pairs | — | 27774 / 1122686 |
| Sum per-instance process CPU ms (repeat 1 / 2) | 1168.59 / 1124.78 | 3900.90 / 3840.53 |

169/200 instances had at least one elimination, 167 fewer normalized clauses, 119 more literals than original. Fewer/equal/more DPLL nodes: 59/77/64. Total nodes +5.2%, DPLL clause visits +0.50% even excluding transformation overhead, no success gain. End-to-end local Python CPU time ~3.3–3.4x direct. Fewer CPU ns on only 4 and 3 items in each repeat. Visits and pair counts are distinct operation proxies, not summed into an artificial hardware metric. Surviving variable mask includes variables that no longer occur but were not explicitly eliminated. Not measured energy, guarded runner, or hardware throughput. This straightforward elimination implementation scans all candidate variables and may be inefficient; no conclusion other elimination criteria/solvers could not improve. Instance-level transformed formula may have more literals despite fewer clauses. This is exactly why syntactic size alone cannot predict solve cost.

First run completed outputs but JSON serialization failed on np.int64 masks. Changed encoder to convert each literal to Python int, and corrected a nonsubstantive placeholder in RULE text; no change to rule conditions or selection. Complete rerun produced both solution files byte-identical to first-run hashes; timings recorded only on complete rerun. No retuning.

Independent review: checked resolution/projection, reverse reconstruction and cap treatment and independently verified all 400 assignments using ordinary Boolean clauses AND pinned SAT checker; the input/key hashes matched. Independent signed-literal-set replay reconstructed all 370 elimination steps, every candidate choice, reduced clause/literal/mask counts and all preprocessing counters. No claim independent timing replay. 
Native evidence: result.json.gz stores per-item statuses, assigned bytes, transformation traces, exact counters and timing reps. dev.in.gz and dev.key.gz retain exact input and empty keys. Direct and transformed framed outputs, checker responses, and first-output hashes retained in archive. Reproduce in scratch using Python with NumPy, run original pinned check.py separately. No production adoption.
