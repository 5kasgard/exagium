# Historical evidence-construction replay (2026-12-29)

Predeclared question and decision: [HISTORICAL_CONSTRUCTION_PLAN.md](HISTORICAL_CONSTRUCTION_PLAN.md).
This is a **source construction** result, not a score, learning or generalization result.

## Population and procedure

- Main snapshot `eb45f2cf23ebdf751602cb569bf03fe2f516897e`: Git recursive runner tree (not truncated) independently matched the 24 paths, 12,587,791 bytes and 24 blob identities in [replay-population.json](replay-population.json). No result was omitted or rewritten. The bytes came from a retained repository archive and matched those Git blob identities.
- Source revision `c92cceb82ae0dacf123358a9f937862d6a8c872a`: compared with PR head `967dc22d561a830b6ffd50f2f633d4037a40d33f`; runner changes were only the replay plan/population, and task, loop, counter and record trees matched. The 71 required source blobs in [replay-source-blobs.json](replay-source-blobs.json) were checked before running the producer. Candidate population must match the pinned tree.
- On the local ChatGPT Linux executor, run `python3 -I runner/proposals/historical_replay.py --output replay.json`. The runner uses the existing native `contract`, `compatible`, `references` and `freeze` functions; the one-variant budget per record is from the fixed plan. It checks the exact source edit, untouched infer.c and resulting hashes without running candidate code.
- [historical-replay-result.json](historical-replay-result.json) is the full per-record/candidate diagnostic output; independent reviewer reproduced it byte-for-byte. Repeat requires the exact pinned source tree. The replay is limited to this known well-formed population; it is not hardened for arbitrary new record shapes or unknown tasks.

## Outcome

| Outcome | Records |
|---|---:|
| Frozen source variation | 9 |
| Contract mismatch | 11 |
| Applicable contract/reference, but no mutation | 3 |
| Applicable contract, but no eligible reference | 1 |
| Unavailable, unparseable or non-result | 0 |
| Total | 24 |

95 candidate rows in total; 47 native eligible reference rows (24 distinct task/source pairs). The 9 freezes are 5 distinct task/variant pairs across adult, optdigits, text and drift, but **only 3 distinct changed source pairs**:

- label-gbdt: 7 freezes; tuple literal `2` → `1` (depth parameter); same bytes across three label tasks.
- label-linear: 1 freeze; `3e-3` → `0.0015` on optdigits.
- online-logreg: 1 freeze; `300` → `150` on drift.

11 contract mismatches: 4 text cards, 3 optdigits cards, 2 adult cards, 2 SAT checkers. This does not show that an older result is wrong for its own historical contract. For the 13 compatible records, 9 candidate rows have changed source; 8 lack the required per-item scores; 4 have no current source directory (these also lack per-item scores). These flags are nonexclusive. All three compatible SAT records contain unchanged sat-zeros (no mutation site); their recorded sat-walksat source differs. One anomaly record contains only summary scores; four search candidate directories are absent. These are independent applicability, representation and artifact-retention constraints, not evidence of failed historical execution.

## Limits and next question

No candidate was executed, no fresh task score produced, no paid model call and no admission. Local `runner.jail.check()` refused: bubblewrap could not create a NETLINK_ROUTE socket (operation not permitted), confine reported Landlock ABI -1 (requires 4+), and valgrind was absent. Do not bypass this check.

Neither historical applicability nor repeated edits establishes utility. The next evidence gap is source recovery across revisions (without weakening current contract checks) and whether frozen variants improve a task-linked, predeclared score/cost decision under the existing guarded runner. Recovering an old source is not permission to accept an old score for a new contract. No change to keyed jobs, gates, task cards, score policy, or runtime authority.
