# store/ — the knowledge store (queue P11, smallest version)

One SQLite file rebuilt by script from the repo's own records; never hand-edited, never the source of truth (the
records and the ledger are). Delete it and rebuild: nothing is lost.

    python3 -I store/build.py .            # writes store/forge.db (not committed)
    python3 -I store/query.py              # wins per task, coverage of outside problem kinds, debt
    python3 -I store/seed.py               # refresh store/seeds.json from Hugging Face and OpenML

- **What goes in:** task cards, hand-built candidates, runner results with per-item scores, the free proposer's
  `result.json` files (proposals branch), and outside problem kinds (`seeds.json`: Hugging Face's model pipeline
  tags, OpenML's task types, with source URL and hash of what was fetched).
- **Status is derived, not set:** seeded (outside list only), stubbed (exists, never tested: not scored yet, or its record
  is unreadable), evaluated (scored, including a proposal measured below the floor or kept in `ineligible_item`), failed (tested and judged not valid
  without a score: crashed, did not reproduce, no program in the reply).
- **Debt is counted, not hidden:** every record not ingested is a row in `skipped` with its reason.
- **A failure is a result, not debt:** `outcome` has a row for every proposal: valid, not valid with the reason (the error
  that crashed it, what `infer` exited with, or that it ran below the floor, then with its scores), not scored, or no
  reply from the provider.
  `query.outcomes` counts them per task. Until 2026-12-22 all of it was "proposal not valid" in `skipped`: 5,093 of 7,073
  rows, more than half of them calls the provider had never answered. What is left there of the proposals (P44): 1,707
  scored before per-item scores were kept (2026-12-02), which only running them again could recover (CPU time, no model
  calls), and 200 waiting for a rescore. Also 97 measured below the floor before then, whose per-item scores are debt too.
- **Eligibility is a column, not a deletion (2026-12-23):** `outcome.eligible` is 1 or 0 under `outcome.objective`, today
  judge.py's rule (extracted, reproduced, dev mean over the floor by 3 standard errors), and empty where nothing was judged
  (no reply, not scored, unreadable). It copies the verdict each `result.json` recorded when it was scored; it is not
  recomputed under today's judge.py, and does not yet say which version of the rule produced it. A proposal not eligible keeps whatever per-item scores it has in
  `ineligible_item` (same columns as `item`), out of `wins` and every other query that reads `item`: under another
  objective or constraint it may be the part that helps. A damaged `result.json` is `unreadable` (and debt), never a
  failed proposal (so is one without a true/false `valid`), and a build that reads proposals stops if
  `runner/proposals/judge.py` cannot be loaded, since only it can tell an unanswered call from a failed idea. Scores of a
  run that did not reproduce come from that one run. A `peritem.json` that is damaged, inconsistent (its scores do not
  match its `n`), unlabelled, or names another task or split is debt with that reason, never stored under the record's
  task. Per-item scores recovered later by a replay (P44, `runner/proposals/recover.py`, `.github/workflows/recover.yml`)
  carry a `recovery.json`. Verified means: the replay's output stream hashes to the original run's own counter record on
  every round, the proposal's other own records and their weights and input digests come back equal (baselines' records
  are reported, not required), and every score follows
  from its output and a dev key built in the record job whose sha256 is the one main's task card pins. The stored bytes
  are built there from verified values only (computed scores, re-packed outputs, the original summary and run), never
  taken from the replay. The original run and its commit come from the plan; software versions and timings are as the
  replay reports them. They reach `item` only when it says verified, names the very bytes of that `peritem.json` and
  they average to the recorded mean, and each admitted one gets a `recovery` row (original run, replay commit, software as the replay reports it);
  otherwise they are debt ("recovered per-item scores not verified"). A `result.json` that says valid but lacks its task, mean or se, or whose task or numbers have the wrong type, is
  unreadable. The store is built beside `store/forge.db` and
  moved into its place only when the build succeeds, so a build that stops leaves the previous store.
- **First test (P11):** one query answers "which part wins on which items of which task, at what cost". It does;
  first reading in the README's Progress table (2026-12-02). Any-part-right is a ceiling, not a result.
- **Ledger (P11 layer 2):** `ledger/entries/*.json` become `ledger_entries` (plans, verdicts, orphans); a verdict's
  `plan.seq` links it to its plan. `forecasts` reads structured `body.forecast` (`value`, optional `predicted_outcome`,
  `metric`) and verdict `body.actual`, falling back to prose (`forecasts m near X` / `m=`) for older entries (`000009.json`).
  Malformed, unknown-kind and dangling-verdict entries go to `skipped`.
- **Research cards:** `research/cards/*.md` become `research_cards` (id, title, maker, judged-by-Claude flag, claim count,
  dropped claims, sources read, distinct URLs, queue items named in the text). Cards carry no date, so none is stored. No
  card names a queue item (P-number) today; the id (Q73, R11) is a question id, linked as `card -> informs -> queue:ID`.
  Cards without the header, or whose header id differs from the file name, go to `skipped`.
- **Edges:** `edges(src, rel, dst, source, recorded_at)` holds every `edge` row plus `part evaluates task` (from measures),
  `verdict grades plan`, `plan graded_by verdict`, `orphan attests plan`, `card informs queue/item`,
  `author authored|verified|integrated target`, `exp:<name> measured_in run:<id>`, `teacher distilled_into student` /
  `student derived_from teacher` (from `distill/*/lineage.json` and `runner/candidates/*/lineage.json`), and
  `part composed_of stage` / `stage composed_into part` (from `compose/*/lineage.json`). `recorded_at` is the ledger
  entry's `written_at`, contribution's `finished_at`, experiment's `finished`, or lineage `recorded_at`, null where absent.
  Graph views (P21) read this table.
- **Experiments:** `origin/router-runs:experiments/*/*/verdict.json` becomes `experiments` (`name`, `run_id`, `verdict`, `why`,
  `started`, `finished`, `file_commit`, `content_sha256`, `file`) and `exp:<name> -> measured_in -> run:<id>` edges.
- **Authors:** `authors/cards/*.json` become `author_cards` (`author:<slug>`, `model` or `null`, `provider`, `kind`,
  `harnesses`, `roles`, `first_seen`, `source`) and `authors/log/*.json` become `contributions` (with `session_ref`,
  `context_segment`, `via_account`, and `attribution_source`) plus typed `authored`, `verified`, and `integrated`
  edges. Invalid cards, logs, unknown `attribution_source` values, or references to unknown author cards go to
  `skipped`.
- **Actors & loops (S1-11):** `worker-runs:ledger/calls.jsonl` joined to `pilot:audit/2026-11-17/queue.json` becomes
  `actor_measure` (all-time and trailing-72h calls, verified pass rates, USD/pass, tokens, and latency per `(actor, slot)`),
  `actor -> fills -> slot:<slot>` edges, and `loop:worker` health in `loop_health`; `ingest_proposals` also records
  `loop:proposer` rolling-1000 health in `loop_health`.
- **Not yet:** router prose benchmarks (`router/bench*`) and automated calibration checks over structured forecasts.
