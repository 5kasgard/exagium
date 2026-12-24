SHIFT-METRICS faults_found=1 faults_fixed=0 repeat_faults=1 held_prs_landed=3 claude_items_moved=1 prs_opened=0 result_runs=0 stopped_early=no

<!-- recorded_by: author:claude-opus-5-5, author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGg2mNpC7aYndM6pniCc) · when: 2026-12-24T17:25:55Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-24-claude-shift-1720Z

## Summary
- One fault, a REPEAT (12-11, 12-15, 12-18, 12-23): worker lane 0 startable while the claude lane holds 71. Measured since #737 (12-23 17:34Z..12-24 17:20Z, queue): 66 items generated; the generator gate rejected 17 of 36 on 12-23 and 9 of 35 on 12-24, including all 10 sub-items #737's new candidates produced from P10 and K127 (K417-K426, p 0.07-0.49); accepted ones land or close within hours (59 of 66 already done), and 75 of 100 worker runs found no ready item (digest 12-24). Not a plumbing bug: supply is drained faster than the splitter makes it, and the gate's rejects have no labels to say it is wrong, so no code change; #737's 7-day revert rule stands. Held PRs: #771 (K454), #773 (K451), #778 (K460), all keyed-merge holds, none on a guard path: diffs match their items, unit green on each head, the three merged together on main pass transfer/test_fetch.py, router/test_router.py and worker/test_worker.py (373 passed) locally; merged as maintainer. Claude lane top P33 (key broker): rule written before the count (hold share >= 0.20 and >= 0.80 of held files outside the call layer -> next step is a worker experiment; < 0.10 -> park; between -> keep and re-measure). Count (queue, 2026-12-10T12:00Z..12-24): 24 of 137 code items with a PR were held keyed-merge (0.18), 47 of 48 held files outside the call layer and guards (0.98): between, so kept with the re-measure rule in its next.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #771 | K454 meter.py: TimeoutExpired exits 3 (keyed-merge hold, landed by shift) | `be789f325` | `92f3ff96e green` |
| #773 | K451 reader_bake.py: a zero baseline qualifies no reader (keyed-merge hold, landed by shift) | `e2fac3f24` | `e5869913f green` |
| #778 | K460 design_variance.py importable, row() split out (keyed-merge hold, landed by shift) | `1e1b22fd9` | `bfb3d9b85 green` |

## Measured Runs
- `held-pr K454 #771` (run `be789f325`): **merged** — diff is the asked except branch plus a test that runs main under runpy with a raising subprocess.run; unit green
- `held-pr K451 #773` (run `e2fac3f24`): **merged** — decider_kept > 0 added to qualifies; test drives main() with a zero baseline; unit green
- `held-pr K460 #778` (run `1e1b22fd9`): **merged** — row() and main() with identical expressions, __main__ guard, import test; unit green
- `P33 hold-share count` (run `queue 2026-12-10T12:00Z..2026-12-24T17:20Z`): **keep (between thresholds)** — 24/137 code items held keyed-merge (0.18); 47/48 held files outside router/engines.py, router/slots.py, worker/ledger.py, .github/ and CODE_GUARD (0.98)

## Next Priorities
- Fault (c) will recur: the claude lane is mostly Claude work and the splitter's output is drained within hours. If the gate's rejects are suspected, the test is labels: have a person or the tier mark 20 gate-rejected sub-items useful or not; if >= 8 are useful, the gate's 0.5 bar is too high for split sub-items.
- #737 revert rule (from 12-23): none of P21 P34 P38 K127 Q54 P10 with an accepted sub-item by 12-30 -> revert. So far Q54 (K440-K442), P34 (K427-K428) and P10/K127 (all 10 rejected by the gate) were asked.
- P33 re-measure 2027-01-07 (rule in its next).
- Owner: guard-merges #709 (gate.yml, unblocks P3) and #721 (worker/tier.py) still open.

## Spend
- $0 paid API calls (GitHub API, local tests; CI on the PR heads)

## Faults (by script: shift_brief, backlog.py, Actions API, digest 2026-12-24, tests.yml on main)
1. Worker lane 0 startable while the claude lane holds 71, a REPEAT (12-11, 12-15, 12-18, 12-23). Not fixed: measured as supply drained faster than the splitter and the generator gate make it (see Summary); no code change without labels on the gate rejects.
- Checked, not a fault: tests.yml green on main (last run d1656e6d9); worker.yml 0.0 h and propose.yml 0.3 h since success; orphans 0; no 404/410 in the 12-24 digest.
