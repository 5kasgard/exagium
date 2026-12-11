# System findings and fix program, 2026-12-12 (series S1)

Source: Claude chat, 11–12 Dec. An independent agent re-derived the key numbers from the primary sources (the Actions REST API by day, `ledger/calls.jsonl` on `worker-runs`, `proposals/LEADERBOARD.md`, and the queue). All six checks matched. Findings are rows `S1-F001`..`S1-F012` in `audit/findings/register.jsonl`. The live map is the "Forge system map: what actually runs" artifact (a snapshot of 4–10 Dec).

## What the data says (4–10 Dec unless noted)

- **Few parts do the running.** 2,924 workflow runs, but 33 of 56 workflows never ran. Two loops took 91% of runner wall time: `propose.yml` 43% and `worker.yml` 48%. Runners are free (the repo is public), so this measures capacity, not money.
- **The worker is mostly idle.** 749 of its 912 runs claimed nothing. Its idle job still ran the generator, the splitter (paid Claude), the classifier and dispatch, then restarted itself after a 10-minute sleep.
- **The proposer has no recurring stop rule.** 4,694 proposals, valid rate falling each quarter (60% to 46%), 1,308 of 2,588 model calls. Its keep rule was applied once, to the first 20. A best-method bar exists only for the text task, from 2 Dec, and none has passed it.
- **Generated work rarely finishes.** Code items by origin: follow-up 16 done / 1 parked, review 19 / 16, generated 48 / 109.
- **Failed code runs end in four main ways** (307 runs, from their `draft.json`):

  | How the run ended | Runs | Share |
  |---|---|---|
  | Reviewer rejected, no repair | 127 | 41% |
  | Approved, then tests or merge failed | 83 | 27% |
  | Undefined name or syntax error | 25 | 8% |
  | SEARCH text not found | 23 | 7% |

  Separately, 31% of drafts with edits were over the 80-line merge cap. PR #488 addresses the rejection and size causes; it is measured on 16 Dec.
- **Retries go down fast.** By attempt number, the share reaching a PR is 52%, 23%, 21%, 12%. A retry that carried the rejection reason reached a PR 34% of the time (53/154); one without it, 18% (25/137).
- **Stages disagree with each other.** splitter files vs merge tier files (S1-F001), classifier types vs worker job types (S1-F003), and the queue page count vs what can be claimed (S1-F004). Each disagreement shows up weeks later as a pile of parked work.
- **The record is too thin to learn from.** See S1-F008.

Outside evidence used:

- Self-repair gains are modest once the cost of repair is counted, and are bounded by the quality of the feedback (Olausson et al., ICLR 2024).
- Improvement collapses after the first revision round and is rarely monotonic (two 2026 recursive-self-improvement studies, arXiv 2609.34924 and 2607.25886).
- Long-context code understanding drops sharply past about 32K tokens (LongCodeU, arXiv 2503.04359). The repo is about 1M tokens of code, workflows and docs.
- Tool-using agents and fixed pipelines score within about 4 points of each other. What helps is running the code to check it, not more tools (arXiv 2509.13941; Agentless; SWE-agent).

## Diagnosis (hypothesis, tested by the program below)

The system is not failing because of volume. It fails because:

- each stage enforces its own rules and nothing checks that they agree;
- self-continuing loops run with no recurring measure of whether they still pay;
- the record of what happened is too thin for the system to see its own behaviour.

Each of these turns into an accumulating pile.

## Program (order follows dependencies; each item states its decision rule before it runs)

1. **One source of truth for each rule, and a test that the stages agree** (S1-F001, F003, F004). The splitter asks the tier's merge rule rather than keeping its own copy. Work types with no worker get an explicit state instead of sitting in "open". The queue page counts only claimable items. A cross-stage test fails when two stages disagree.
   - *Keeps if:* re-running the parked items through the shared rule removes every "files a person must merge" refusal, and the test catches all three known contradictions when they are planted back in.
2. **Loop governor** (S1-F002, F007). Every self-continuing loop declares a yield measure from its own record and checks a decision rule every cycle. Capacity a loop gives up goes to queue work, not to idling. The proposer and the idle generator/splitter come first. PR #491 waits for this.
   - *Keeps if:* model calls per finished result fall and results per week do not fall, measured over two weeks.
3. **The system sees itself** (S1-F008). Every stage writes one event schema: item, stage, actor and model, rule version, outcome, reason, cost and time. Evidence goes to durable storage. A scheduled job computes the interaction map (paths, loops, where work dies, cost per path) from that record.
   - *Keeps if:* the computed map surfaces the S1 contradictions and the failed-then-failed loop without being told about them.
4. **Routing** (S1-F010, F009). Free decision models are tested against Haiku on a known-answer set of past tier decisions (`decisions-probe.yml`). The coder gets sandboxed test feedback; that design goes to an independent security review and the owner, because it crosses the keys/execution boundary.
   - *Keeps if:* a free model matches Haiku within the measured error on the known-answer set.

Measurement already scheduled: PR #488 effect, 16 Dec, 09:47 UTC.

## Corrections after further checks (same day)

- **S1-F002 is weaker than first written.**
  - The proposer does not crowd out other work. NVIDIA calls peaked at 290 of the 1,000-a-day cap (4–10 Dec, `ledger/calls.jsonl`), and the worker used very little of that pool.
  - It still adds about 1 entry to the accuracy-cost front per ~360 proposals (13 of 4,694).
  - So it needs a recurring decision rule, but it is not the cause of the idle worker.
- **The worker is idle because nothing open can be claimed.** At the time of writing, the queue page shows "Can run now (0)" and 75 open items with no executor.
  - By predicted type: experiment 30, code change 11, owner action 10, held 9, build 7, analysis 7, sandbox/workflow 6, and 12 others.
  - The "experiment" ones are programme-sized (for example P21, P25, P29) and the splitter has already failed on them. The splitter can write `experiments/<name>.py`: experiment-file code items finish 14 done to 17 parked, against 70 to 110 for other code.
  - The gap is reducing a programme item to one concrete experiment with its rule fixed before the run.
- **The real S1-F001 mechanism, from `worker/tier.py` around lines 415–427.**
  - An approved PR on a path only a person may merge is held "for the Claude tier", meaning the scheduled Claude shifts. Those were cut to one a night on 2026-12-11.
  - Rejected ones are re-split, but every piece touches the same protected files.
  - Of 80 worker code PRs: 24 merged (median 6.8 h), 53 closed unmerged, 3 open.
  - Design: `merge-boundary-design.md` (independent security review requested).
- **New pile, S1-F013.** `render.py` printed about 150 notes of live items that write the same paths with no order or batch between them.
