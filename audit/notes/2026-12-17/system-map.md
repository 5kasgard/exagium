# The Forge: whole-system map, 2026-12-17

Measured from the record: workflow runs (GitHub REST), the queue on `pilot/lgn-20261115`, `ledger/calls.jsonl` on `worker-runs`, the proposals branch, PRs, the Cloudflare account and the code on `main` at a9c55a5. The window is 2026-12-03 to 2026-12-16 unless a row says otherwise. Details on everything outside the core loop are in `periphery.md` (same folder). Anything not measured is marked UNMEASURED.

## 1. What the Forge is for, and what it does

The owner's stated aim: agents that build, test and distil AI parts. Success means parts that measurably beat alternatives, chosen by data, with zero human steps.

What the record shows the system doing:

| Part | 14-day activity | Output toward the aim |
|---|---|---|
| Proposer (`propose.yml`, ML candidates on optdigits / text / adult) | 866 runs; 2,586 of 5,241 model calls (49%); 29M of about 42M tokens (about 70%) | 5,661 proposals all-time; 0 beat the best known method; 0 on the front in the last 4,694. Its own SWITCH rule stopped it on 12-16 01:11Z. Nothing replaced it. |
| Experiments (`experiment.yml`) | 30 runs | 1 verdict in 14 days (K199: fails). K202 got as far as running, then its rule returned "H1", which isn't a valid verdict. |
| Worker loop (worker, tier, split, generate) | 1,867 worker runs, 138 tier runs | Almost all of it works on the Forge's own code. Of 259 code items, 8 touch product code. |
| Research (`research_job`) | 49 no_claims in 14 days | 8 cards merged. `generate.py` reads them, so research does feed new items. |
| External compute (Kaggle, Modal, E2B, CF containers, HF) | none since 12-09 | Kaggle Goedel-Prover failed its time rule. Modal: only a hello job ever ran. HF: no compute lane exists. |
| Deployed services (6 Cloudflare Workers, LobeHub) | forge-act's crons are the system clock; forge-connector serves the Exagium MCP | The act and agent tools haven't been used since 11-28. Chat had 9 requests in 14 days. dash-snapshot rebuilds its data 24 times a day anyway. |

**Finding A.** The one product line that builds and tests ML parts used most of the compute, gained nothing for about 4,700 proposals, and has now stopped. Everything else that runs is machinery about the machinery.

## 2. The work loop as a flow (14 days)

| Stage | Count |
|---|---|
| Items created (generator, splitter, follow-ups) | 200 (70 on 12-16 alone, after #549 raised splitter candidates from 0 to 22) |
| Worker claims | 355 |
| Worker PRs opened | 109 |
| Worker `failed` | 134 |
| Reviewer or script refusals | 55 |
| Research `no_claims` | 49 |
| Tier `redo` / `resplit` / `solved` / `confirm` | 104 / 67 / 21 / 3 |
| Merged by the loop itself | 9 worker merges (8 research cards, R163 among them) + 3 tier confirms |
| Experiment verdicts | 1 |
| **Finished by the system** | **13** |
| Closed by the drain rule, no work done | 152 (103 of them on 12-11) |
| Closed by people or chats (Claude, chat, Antigravity, PR) | 51 |

Queue now: 723 items. 510 done (131 of those by drain), 110 open, 67 parked, 18 escalated, 16 in review, 2 waiting on the owner.

**Finding B.** Items come in at about 14 a day. The system finishes under 1 a day itself. A cleanup rule and people take care of the rest. Adding generation, as my #549 did, makes this worse: the bottleneck is finishing work, not finding it.

## 3. Why the loop can't finish: the merge boundary

`worker/tier.py:180-230`. Without a person, the system may merge only a lone `experiments/<name>.py` (not `run_one.py`) and research cards. Everything in `worker/`, `router/`, `transfer/`, `runner/`, tests, `.md` prompts and workflows goes to the owner. The reason is real: jobs that hold keys run those files.

Effects:
- 12 worker PRs are open now (#557–#571). 10 of them change `worker/`, `router/` or `transfer/`. The other 2 (#559, #570) are experiments that also edit `experiments/test_experiments.py`. That file isn't the item's own, so they escalate too.
- The splitter and generator keep proposing exactly these Forge-internal changes. The system's main output is work its own rules don't let it land.
- The owner's standing aims are "zero human steps" and "nothing to the owner that data can settle". On 12-12 he agreed that approved keyed changes could come to him as one daily list while the protected set shrinks. Nothing has shrunk it since.

**Finding C.** "Work on itself" plus "don't let model-written code into keyed jobs" plus "zero human steps" can't all hold together. Fixing joints one at a time inside that box can't produce an autonomous loop.

## 4. No feedback: results don't change behaviour

- Experiment verdicts go to `router-runs` as `verdict.json`. The only reader is `store/build.py`, and no workflow runs it. The connector shows them; nothing acts on them.
- The selector (`router/selector.py`) learns from worker call outcomes (`provenance.py` → `ROUTER_OUTCOMES_JSON`) and nothing else. No verdict, research card or proposer result changes routing, budgets, what gets generated, or what gets pruned.
- `record.yml` runs daily, but the ledger's last entry was 12-03. Results from 12-06 to 12-16 aren't in it.
- The budget shares from #550 are set from reservations, not from value. Nothing measures value yet (K269/K270 are filed, not built).

**Finding D.** There's no closed loop at the system level. Even the "full loop" I was chasing (an item reaching a verdict) ends in a file nothing reads. A real loop is: hypothesis → test → result → a change in what the system does next → measured.

## 5. Mass and drift

- Workflows: 56. 23 ran in the last 14 days; 33 didn't (22 finished, one-off or superseded; 10 manual tools; keeper.yml is wired but idle).
- `sandbox-eval.yml` runs every 3 hours (111 runs) and only prints "already ended".
- Branches: 396 (229 of them `worker/*`).
- Dormant code: about 46.5k lines in 8 dirs (agent, investigations, kaggle, modal_lane, probe, runs, transfer, verifications). `loop/` (17.7k lines) survives only as the jail library. The splitter may target the dead `transfer/` but not `compose/` or `distill/`, which hold the newest product results.
- Paid OpenRouter has had 0 successful calls since 12-12 (120 calls). 24 more 403s came after the circuit breaker merged.

## 6. Who acts on the system

63 merged PRs since 12-10:

| Actor | PRs |
|---|---|
| Free worker bot | 20 |
| Claude Code | 20 (6 of them from the nightly shift) |
| Antigravity | 15 |
| Claude chat (this project) | 8 |

Every merge shows under the one 5kasgard account, and authorship trailers stopped for everyone but Antigravity after 12-08. Several actors change the same joints without a shared view. #566 and #567 (nightly shift, 12-16) fixed parts of the same loop this chat was working on, and this chat didn't know.

## 7. Docs vs reality (selected; full list in periphery.md §5)

FALSE:
- README says #544 is open; it merged 12-16.
- "Everything runs on free compute": 885 Haiku and 310 paid OpenRouter calls in 14 days.
- "Pools probed daily": router.yml and keys-probe last ran 12-10.
- "Every automated change records authorship": it doesn't.

STALE:
- The coder order.
- Claude shift cadence.
- "Proposer runs 24/7".
- `loop/` described as the scorer.

## 8. The few causes behind most of the effect

1. **No actuator.** Results don't change behaviour (D). Until something consumes a measured result and changes what runs, no amount of loop-fixing produces progress.
2. **The merge boundary vs self-work** (C). The generator's target set and the auto-merge set barely overlap.
3. **Production ≫ completion** (B). Items are made about 15 times faster than the system finishes them, and the drain hides the gap.
4. **The product line is narrow and stalled** (A). The ML search ran on 3 toy tasks, beat nothing, and has stopped.
5. **No shared view across actors** (§6). That's how my fixes, the nightly shift's and Antigravity's overlap or miss each other.

Each joint fix this chat made in the last two days (#546–#553) sits inside causes 2 and 3. None of them touches cause 1, 4 or 5.

## 9. Hypotheses to test, not decisions

Each one is set against the cheapest measurement that could kill it:

- **H1, an actuator first.** One consumer turns verdicts and proposer results into config changes, with a reversal condition: routing weights, generator priorities, what gets pruned. Kill test: replay the 14-day record and count how many decisions it would have changed. If it's 0, the record holds too little signal and the experiments are the gap, not the actuator.
- **H2, generate inside the merge set.** Generator and splitter targets are restricted to what can land without a person (experiments, cards, a new sandboxed `product/` area with no keys), and Forge-internal changes become a ranked daily list for the owner. Kill test: of the last 200 items, how many could have been written inside the merge set? If almost none, the boundary must move instead, by moving the keys out of the jobs that run that code.
- **H3, cap creation at measured completion.** WIP limit: new items only while the open, review and escalated count is below N, with N set from measured throughput, so the pile can't grow. The owner rejected throttling on 12-11 to hide a pile; this differs because it holds intake to measured finishing capacity, and the queue makes everything visible. It still needs his say.
- **H4, restart the product line wider.** The proposer resumes on tasks chosen by data (the owner's scope: PFNs, provers, distillation, hardware-bound metrics), not the 3 toy tasks. Kill test: does a new task give any front entry in its first 200 proposals?
- **H5, one shared record for every actor.** Every agent (shift, Antigravity, chats, worker) reads the same current-state file before acting and writes to it after. Kill test: count overlapping or contradictory changes per week before and after.

---

## Corrections from the independent check (separate agent, same morning): these replace the figures above where they differ

- **Finished by the system: 34, not 13.** The 13 missed 21 `tier solved` null results (R117–R160), which are legitimate research outcomes under the owner's 11-25 rule. That makes production versus completion about 6–7×, not 15×.
- **The drain's 152 did not all close untouched work.** 59 were gate rejects that were never claimed. 93 were failed sub-items: 61 claimed, 52 with PRs, all redone or re-split.
- **Items created:** 248 by earliest timestamp (generated_at, filed_at or first run), not 200.
- **The 55 `guard_blocked` are coder failures** ("no accepted edit"), not reviewer refusals.
- **Why the open worker PRs sit (13, including #540):** not the merge boundary but **budget starvation**.
  - Every tier run after 11:34Z on 12-16 logged "would use capacity held for other departments" and then "no Claude API budget today". Causes:
    - the #550 shares, sized from reservations (tier 0.064);
    - hand per-call estimates (tier reserves $0.004 per call against a measured worst of $0.00086).
  - #559 and #570 are inside the auto-merge set.
  - Fixes: the budget shares on worker-runs were resized from measured spend (2026-12-16 19:55Z), and PR #572 makes the ledger reserve at measured cost.
- **Proposer:** 0 on the front in the last **1,000** (not 4,694); "0 beat the best known" covers text only (BAR). 879 proposals beat label-linear, and there are 13 front entries.
- **Actuators already exist** (propose.yml's own verdict, the scores and store lineage in the prompt, the circuit breaker, budget shares, tier redo reasons, facts/check). store/build.py *is* used (propose.py, shift_brief). The narrower true claim: nothing ties **value results** (verdicts, front entries) to choices.
- **§8 is missing the largest cause:** coder output quality. "No accepted edit" is 125 of 134 worker failures and 83 of 171 tier redo/resplit events. The merge boundary accounts for 44 tier events.
- **H4's kill test passes by construction** on an empty front. The reward must be beating a measured reference set before the run. That is how PR #573 is built.

## What was done from this map

- PR #573 closes the proposer's loop: results choose the next tasks, with a measured reference per task. CI dry run 49889019184 passed.
- PR #572 makes reservations use measured cost.
- `budget.json` was resized by measured spend, finishing step first.
