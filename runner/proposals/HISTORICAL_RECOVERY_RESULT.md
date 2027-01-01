# Historical source recovery — 2026-12-29

Predeclared [plan](HISTORICAL_RECOVERY_PLAN.md) at 0e7785d384ef204118ede416ec82f4d0df01815d before this run. Population fixed by the earlier [historical replay](HISTORICAL_CONSTRUCTION_RESULT.md), source c92cceb82ae0dacf123358a9f937862d6a8c872a, result snapshot eb45f2cf23ebdf751602cb569bf03fe2f516897e. All nine affected records (six label-knn, three sat-walksat), not a sample of successes.

## Method and result

The Git commits-by-path API returned three revisions per directory; page 2 was empty for each. The six complete directory listings and all 12 historical source blob identities are in [recovery-history.json](recovery-history.json). The local ChatGPT Linux executor materialized 96 Git-blob-verified files (7,021,665 bytes; 71 pinned source blobs, nine original dev result blobs, 12 historical source blobs, four replay/plan files). Candidate source was read, not imported or executed. The replay uses the existing native constructor, verifies the original bytes and entire current candidate inventory, selects the newest exact historic pair in API order, and compares references and one-variant freeze with and without that specific historical root. All current task cards, checkers, canonical data identities and baseline source are unchanged.

| Metric (nine targeted records) | Before | After exact recovery |
| --- | ---: | ---: |
| Native reference rows | 36 | 45 |
| Frozen records | 6 | 9 |
| Abstentions | 3 | 0 |
| Distinct changed-source identities | 1 | 2 |

- Nine of nine changed-source rows matched exactly; each had one matching historical revision. Nine of nine were newly recognized references.
- All six label-knn rows match 8f46c378151ce1317e52261cd02efc00834f3aac. They add a reference, but label-gbdt remains the selected parent: no output change.
- All three SAT rows match 249be529b9f625b7efc0cd739a58b25f470a515b. Each abstention changes to a freeze, with the **same** byte edit (noise parameter 500 to 250 at train.py bytes 258–261) and unchanged historical infer.c. Three freezes are one distinct changed-source identity, not three independent discoveries.
- [Full result](historical-recovery-result.json) retains the per-record observations and hashes. Result SHA-256 7ab2773e93921fa118b6a0a0cc3af95dc95666f11e2ef4ea66a16acbadfef5ec. Two local replays and the independent reviewer produced byte-identical output. The reviewer independently queried the path histories and directory listings, rehashed the historical blobs, reconciled all nine target rows to original evidence, and checked the safety caveat.

## Decision and limits

Exact recovery converts unavailable source into recoverable documentary evidence under a matching record contract. It does **not** prove present-day safety, utility, score transfer, or admission. In particular, the recovered SAT inference implementation predates cf637e570a304fd0469f4547a6cec060ea0515b1 (F124, rejects invalid literals before indexing); the native source edit deliberately leaves infer.c unchanged. The recovered label-knn pair predates subsequent tuning and inference fixes (ef9b4ade and 7251a96a). **Do not dispatch or admit any of these recovered historical candidates.** The source bytes are not reintroduced into the repository; only pinned identities and documentary replay are retained. No candidate executed, no fresh scores or paid model calls, no jail bypass, no guard/workflow/queue/paid proposer change.

The observed gap is sharper than source retention: recorded compatibility and operational acceptability are different. An old result can point to a useful change without licensing the old implementation. Follow-up: transfer and revalidate a hypothesis on the current corrected implementation, preserving that the new exact code identity has no old score attached. A guarded current-code dev experiment must be separately authorized/predeclared and evaluated against relevant current comparators; do not use repeated development records as held-out confirmation. Do not claim that success here generalizes to arbitrary source recovery or autonomous problem formulation.

Replay on a checkout with the exact pinned current source and original result bytes; materialize each historical directory in the manifest under HISTORY_ROOT/<commit>/<repo-relative candidate path>. Verify Git identity before replay:

```sh
python3 -I runner/proposals/historical_recovery.py --history-root HISTORY_ROOT --output recovery-replay.json
cmp recovery-replay.json runner/proposals/historical-recovery-result.json
```

This is a fixed retrospective replay of recorded Git observations, not an online recovery service. No universal registry or altered selection rule is proposed.

