# Q87: does the single queue.json cost enough to shard? (Claude shift, 2026-12-02 ~23:00Z)

**Rule (fixed in Q87 before this run):** shard only if lost races or retries cost more than 5% of worker runs in a week;
otherwise record a null and keep the file.

**Why not K106/K107:** K106's own spec said lost races are not in git history (queue_ops pushes with captured output),
so its experiment could only return `invalid`. They are recorded elsewhere: every claim writes `attempts` (or
`lost_races` when all TRIES=5 lost) to claim.json, uploaded as the `claim` artifact of each worker run.

**Method:** `q87_claim_races.py` (this folder) downloads every `claim` artifact (594, created 2026-11-18T11:13Z to
2026-12-01T22:38Z; expiry 90 days) and counts retries = attempts - 1. Worker-run totals per week from the Actions API
(`workflows/worker.yml/runs?created=<range>` total_count).

| ISO week | worker runs | claims with an item | claims that retried (one lost race each) | gave up (5 lost) | lost races / worker runs |
|---|---|---|---|---|---|
| 2026-W47 (16-22 Nov; artifacts from 18 Nov) | 592 | 338 | 10 | 0 | 1.7% |
| 2026-W48 (23-29 Nov) | 1116 | 205 | 6 | 0 | 0.5% |
| 2026-W49 (30 Nov - 1 Dec, partial) | 292 | 51 | 4 | 0 | 1.4% |
| last 7 days (24 Nov 22:40Z - 1 Dec 22:40Z) | 1075 | 182 | 9 | 0 | 0.8% |

**Verdict by the rule: fails (no shard).** Highest week 1.7% < 5%. Limitation: release pushes also retry and are not
recorded; even if they lost as often as claims, the highest week would be 3.4%, still under 5%. Each retry costs one
fetch + reset + commit (seconds) inside a run of 10-11 min median, so seconds lost are small as well.

**Not measured by this rule (separate cost):** every claim rewrites the whole 1.2 MB file. That is a size/merge-surface
question (#256, GLM rec 3), not contention; it is not evidence for sharding under Q87's rule.

Decision: keep the single file; Q87 done with a null result; K106 and K107 superseded by this measurement.
