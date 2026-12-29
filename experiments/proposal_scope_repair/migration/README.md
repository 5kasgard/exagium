# Historical dev score reconstruction — second stage of #852

This is a **read-only evidence audit**, not the production provenance migration.
Pinned proposal archive `f36ce9b4abd70b47ad1dc98ead4a10c3d14b00f6`;
SHA256 `99bf828ceb02f07d001d8b0cb4846a650746faa576afa94b823aa158f6865e1b`.
Current scoped allocator: #852 head `7f5040821d55c3d2dc932a1c266e3c8380a37b55` (integrated source `a515782e8e8a3c5afeb826d4a1643b50db86368a`).
Analysis on 2026-12-27 Brisbane local time, not an actual guarded runner invocation.
No candidate execution, formal test scoring, model calls, archive rewriting or deployment.

## Decision rule before admission

Reconstruct only under a successful first-attempt main `propose.yml` actual
score run (never substitute the proposal name); verify exact checkout path→blob
identities, score job checkout/build/evaluate/peritem chain, current label
checker/record parser, four card data digests, identity of summary and per-item
record, binary score vector, mean/SE and packed prediction shape; recompute
each item against development key bytes with the exact card digest; bind
the own N and 0 counter records to the run's UTC interval and validate their
canonical record content hashes, input/output hashes, confinement metadata,
two agreeing repetitions, executable/weights identity and marginal Ir/item.
If any required identity is missing or ambiguous, exclude.

All 1,190 distinct actual score-run IDs located via 33 pages of the public
workflow listing (3,208 distinct runs at collection); 1,189 succeeded on
first attempt and 1 was cancelled. Exact Git tree paths cover 132 eligible
checkouts, 26 unique blobs, 10 workflow/runner pairings. The five workflow
versions use default score-job checkout and build the task in that checkout,
execute `runner/run.py evaluate --split dev` and extract that same dev JSON;
versions differ in task/ref selection, repair and control-plane behavior.
All six runner versions have identical AST of `task()` validating the card's
file digests before evaluation; evaluate writes score items, output stream,
run ID and count deltas, and the same peritem writer is used. The checker
and parser blobs are identical across the scored checkouts. This is source
reconstruction, not the original guarded dev JSON.

## Measured

| Task | Item records | Current | Older scope | Excluded |
| --- | ---: | ---: | ---: | ---: |
| Adult | 375 | 374 | 0 | 1 |
| Anomaly | 691 | 466 | 225 | 0 |
| Optdigits | 682 | 682 | 0 | 0 |
| Text | 321 | 319 | 0 | 2 |
| Total | 2,069 | 1,841 | 225 | 3 |

2,066/2,069 records reconstructed, representing 6,383,854 item scores;
5,933,854 scores current scope. The two K202 anomaly cohorts share the key
digest but have different input/training digests; label equality is not
dataset equality. 42 records had older and newer N/0 counter pairs in their
folders. Filtering by actual score-run time and then requiring a unique
pair resolved all 42, rather than selecting the first filename. Two text
records have per-item measurements but no corresponding mean in the current
result.json (prop-47029524115-1, prop-48664763469-1); one adult record
(prop-47234240261-2) has a cancelled score run. Preserve but do not admit.

The read-only measured-only scenario has a 446-result window and all four
arms active, with 44 historical-summary conditional reward hits (9 adult,
10 anomaly, 23 digits, 2 text). It is **not a valid live allocation policy**:
unscoped attempts remain excluded (1,316/406/1,067/1,364 respectively),
and 1,802 scored summaries have no per-item record. Reused historical
valid flags are not independently replayed; the reward history is conditioned
on archived summaries and is selectively censored. The immediate obstacle
is reconstructing the remaining failed/answered and scored-no-item attempts,
without treating missingness as random. No production policy activation until
the registered history trial boundary and explicit migration decision.

## Reproduce

* `migration-audit.json`: aggregate, replay scenarios, three excluded IDs,
  and row chunk hashes.
* `rows-*.json.gz`: deterministic compressed immutable row binding to
  actual score run, head, card, summary, peritem, N and 0 counter SHA256,
  vector fingerprint and comparison scope.
* `score_runs.json.gz` and `trees.json.gz`: exact frozen source metadata
  (decompress, script checks SHA256). Source metadata from GitHub API
  workflow listing; clone main for independent historical tree verification.
* `reconstruct.py`: read-only reproducible audit.

From a #852 checkout, decompress metadata in scratch, acquire the exact
pinned archive using GitHub codeload, and fetch one source file per distinct
blob by picking any head/path mapping in trees.json, storing it by blob SHA.
Validate the blob SHA against the Git object header (script does this).
Clone main with `git clone --filter=blob:none --no-checkout --single-branch
--branch main https://github.com/5kasgard/exagium.git` to independently
verify each path→blob tree mapping. Supply existing development keys only
(`keys/<task>/dev.key`, pinned to the corresponding card); no test partition
is needed. Run:

```sh
gzip -dc score_runs.json.gz > /tmp/score_runs.json
gzip -dc trees.json.gz > /tmp/trees.json
python reconstruct.py /tmp/proposals.tar.gz /tmp/score_runs.json \
  /tmp/trees.json /tmp/source-blobs /tmp/keys /path/to/scoped-repo \
  /tmp/reconstruction.json --source-git /path/to/main-git
```

Raw eval digests weren't retained; result is a separately labelled
reconstruction, never a fabricated original. Bind any future migration to the
exact archived bytes again at ingestion; the #829 recovery review found just
such a stale-source race. Do not change the archived proposals branch.

Independent review: separate implementation re-decoded all 2,066 accepted
vectors, repeated the key, SE, paired cost, source tree and evidence hashes;
no duplicate actual score-run/slot, invalid cost or score-run mismatch.
1,838 of the 2,066 reconstructed rows are archive-valid: 1,649 current
and 189 older. The remaining 192 current and 36 older are scored but fail
the historical validity flag. These are distinct from the three exclusions. Eight actual-row controls passed: unchanged old
and current counters; rejected flipped score bit, self-digested wrong counter
output, mismatched zero-run weights, summary/item cost changed together,
counter outside run interval, missing confinement, and wrong dev key.
Each of the 42 rescored pairs was also independently verified.
