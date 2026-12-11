# The whole aim: the system chooses the best of everything it uses, and keeps improving (owner, 2026-12-12)

The owner's aim, in his words: the system should *"dynamically choose whatever is best for the thing, whether model or any other mechanism or tool, and constantly push for the best and most cost-effective. Hence distillation, and all the parts of this."*

This note records that aim at whole-system scope, so no single part (model routing, the queue, the product runner) gets mistaken for the whole. It records a hypothesis and how to test it. It is not an imposed design.

## What gets chosen (every level exists today, each chosen and recorded separately)

| Level | What is chosen | How it is chosen today | Where it is recorded |
|---|---|---|---|
| Who | the actor for a step: a model, a script, a tool or a person | static chains in `router/slots.py`, Haiku in tier/split, load-spreading in `router/pick.py` | `ledger/calls.jsonl` (worker-runs) |
| How | the process: single pass or repair, checker, split shape, retries, cascades | fixed rules; a few A/B arms (`code_job.arm`, `pick_arm.py`) | queue run log, `draft.json` artifacts (they expire) |
| Where | compute: runners, Kaggle, Modal, Cloudflare, the sandbox, and their size | `gpu_route.py`, each lane's own logic | router-runs, lane results |
| What | product parts: classifier parts, solvers, compositions | runner, proposer leaderboard, experiments with pre-fixed rules | `runner/results`, proposals branch, `store/forge.db` |
| Which work | what is worth doing | generator, splitter, queue order | `queue.json` |

Making new options:
- **distillation:** cheaper own models, trained on the system's verified outputs;
- **new candidates:** the proposer, and tool-making (P13);
- **pruning:** retiring what is beaten on every count. This is the weakest part today: 33 of 56 workflows did not run in 4–10 Dec, and loops have no recurring stop rule.

## Hypothesis

The Forge's own core idea for its product is a part, a claim, a test fixed in advance, a verdict from someone other than the claimant, and an append-only record. Applied to the system itself, that idea is the spine:

- every model, tool, mechanism, lane, process and work source is a candidate node;
- each has measured value per unit of cost, from verifiers the system already has: tests, known-answer controls, static checks, review verdicts later confirmed, and result rules;
- one pattern decides: which to use, which to try (exploration), which to retire, and when to make a new one (distil, propose, build a tool).

The S1 findings are what its absence looks like. Each level built its own record and rules, nothing joins them, and contradictions between stages became piles.

## Test against the repo (2026-12-12)

- **Choice logic is spread across about 220 files, and outcomes land in 9 stores:** ledger, queue, results/record, artifacts, router-runs, worker-runs, the proposals branch, the store, and fabric-data. This was a keyword census, so it is noisy, but the spread is real.
- **`store/build.py` already has the right general shape.**
  - nodes on axes (problem, task, part, measure);
  - typed edges;
  - measure rows with cost per item;
  - per-item scores;
  - author cards for models and agents (model, provider, roles);
  - contributions.

  Its docstring says *"Grow and prune rules come later, from measured spread."* So the candidate record exists for the product level. Actors, mechanisms and lanes are not nodes yet, worker outcomes and call costs are not ingested, and the choose, grow and prune rules were never built.
- **Joining the records is possible.** Every store can be keyed back to an Actions run id. The gaps in that key are S1-04 and S1-05, now worker items.

Result: the hypothesis holds well enough to act on. The spine is the existing store, extended to every level, not a new system.

## Order (each step has its rule fixed before it runs)

1. **Measure.** S1-04 and S1-05 put run ids and from/to on every event. S1-06 adds `flowmap`. S1-09 adds the models in use and the models that beat them.
2. **Record.** S1-11: the store ingests worker outcomes and call costs as measurements of actor and mechanism nodes. After that, lanes and process variants become nodes the same way.
3. **Choose.** S1-10: a cascade plus a bandit over verified pass rate per unit cost, one level at a time, starting with models (the evidence: cascade routing with good quality estimators beats routing alone; elaborate routers plateau).
4. **Prune and create.**
   - store grow and prune rules, from measured spread;
   - recurring keep/stop rules on loops (S1-01 for the proposer);
   - distillation once one job has enough verified examples;
   - tool-making where no candidate fits.

The selector is wired into live calls only after it beats today's static choices when replayed on recorded outcomes.
