SHIFT-METRICS faults_found=0 faults_fixed=0 repeat_faults=0 held_prs_landed=0 claude_items_moved=0 prs_opened=#1074 result_runs=0 stopped_early=yes
<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGfzQFGU5kUzbgXaGnAR) · when: 2027-01-01T17:25:38Z · kind: generated (worker/closeout.py) -->
# Handoff: 2027-01-01-claude-shift-1720Z

## Summary
- Faults by script: none. (a) main d4b568bc98 tests push run success; (b) worker.yml last success 16:54Z, propose.yml 16:58Z; (c) worker lane 1 startable (K739) vs claude 72; (d) 0 orphans; (e) digest 2027-01-01 names no 404/410. Held PRs: #1061 (K720) and #1031 (K680) are keyed-merge (experiments/rediscover_cp, transfer-side files in tier.py MERGE_REFUSE), owner-only; none landed. Escalated K738 (G12 lineage, 11 children, all failed): the spec was unsatisfiable. It required wrapping main()'s ~50-line body in place (re-indent ~103 changed lines, run 53164791666) under an 80-line merge gate, and forbade the __main__ wrap that meter.py uses and G1-F060 asked for. Wrote the fix in meter.py's pattern (15+/1-), test fails before (KeyError) and passes after, transfer/test_fetch.py 55 OK; PR #1074 for keyed-merge. The tier resplit K738 -> parked at the same time; G12 parked with owner-only: keyed-merge so split.failed_leaf stops re-cutting it. No claude-lane item taken this shift.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #1074 | transfer/decide.py: exit 3 on an unexpected exception (K738, G1-F060) | `open` | `pending` |

## Next Priorities
- Owner keyed-merge: #1074 (K738, closes G12), #1061 (K720), #1031 (K680; K681 follows), #995 (K645).
- Specs that ask to wrap a function body in place will exceed the 80-line gate when the body is long; the splitter could check the re-indent size before cutting (not done; one instance measured here).
- openrouter_paid still degraded (shift_brief spine deg=openrouter_paid), already raised.
- P33: re-measure on 2027-01-07 with the 12-24 query.

## Spend
- $0 paid API calls
