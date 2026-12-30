# P5: free models propose candidates (plan, fixed before the first proposal)

Written 2026-11-19 before any proposal was requested. Commit time is the registration time. Design from the project doc
`forge-next-item-2026-11-18` (step 4), narrowed by the 2026-11-19 reviews.

## Hypothesis
A free model, given the task contract, one task card, one working candidate as an example, and the current dev scores,
can write new candidates (`train.py` + `infer.c`) that run under the contract and beat the task's floor, often enough
to be worth running unattended.

## How (`.github/workflows/propose.yml`)
1. **reserve** (no key; writes the worker ledger): one NVIDIA NIM call per proposal against the worker's daily caps
   (`worker/ledger.py`, shared with the queue worker).
2. **propose** (holds the key; runs no generated code): `runner/proposals/propose.py` builds the prompt and makes one
   call per proposal to Nemotron 3 Ultra (NVIDIA NIM, free). Tasks rotate over optdigits, text and adult.
3. **score** (no secrets; read-only token): `runner/proposals/extract.py` takes the first fenced block of each kind
   (hypothesis, `train.py`, `infer.c`) and ignores any further same-kind blocks, with size limits, into
   `runner/candidates/prop-<run>-<k>/` on the runner only.
   `runner/run.py reproduce` (twice, in the jail) and `evaluate --split dev` with the card's baselines. Dev only: no
   proposal goes to the test gate (Q25: public test labels could be memorised).
4. **record** (no key; writes the `proposals` branch and the ledger): prompt, reply, files, result and a leaderboard.

**Amendment 2026-12-22 to steps 2 and 4: half of the proposals are shown what earlier ones found.** Up to 2026-12-21 the proposer had been
sent 26 different prompts for 5,655 answered proposals and never a result of its own, and it repeated itself: 752 of 1,674
answers for adult were called label-fm, 334 adult programs crashed on one and the same numpy mistake, and none of the last
1,325 beat adult's best accuracy. From now on the record job writes `HISTORY-<task>.md` (`history.py`, counted by script: the
best so far, the families tried most, the front, the commonest crashes) and `propose.py` tosses a coin per proposal, fixed by
the run id: "history" sees the text, "control" does not. Same model, same one call. Rule, fixed before the first one
(`experiments/proposer_history.py`): over the first 800 answered proposals of each arm, the mean normalised gain (0 for an
answer that did not run or did not beat the floor, 1 for one as accurate as today's best) must be higher with the text by
at least 2 standard errors, tasks weighted by their share. The count is fixed so that looking twice cannot help; 800 find a
true gain of 0.05 (the mean so far is 0.43) 4 times in 5, in about 10 days at 158 answers a day. If it holds, every proposal
gets the text; otherwise the text goes, or is changed and tested again. Hypothesis: it holds, p = 0.6 (Claude Opus 5.6).

**Amendment 2026-12-23, before the first toss (GPT's review of #699 and #700).** The cohort is the first 800 proposals
*assigned* to each arm, in the order their results reached the `proposals` branch, each with the result as first committed
there, so neither a later rescore nor a result recorded late can change a counted outcome or displace one already counted. The measure is the gain per assigned proposal: a proposal with no reply or no score counts 0 against its own
arm, so a longer prompt that times out more often pays for it. The record job keeps task and arm even when no score comes
back. Invalid, never a verdict: under 600 scored in either arm, or when the tasks with 30 or more proposals in each arm hold
under 90% of the cohort. Variance is computed in two passes. Reported beside the verdict and never deciding it: the gain among
scored proposals only, scored and repaired (`known_fix.py`) counts per arm. The repair rule lands with the history coin in one
merge, so the whole cohort is scored under one policy; no bulk rescore counts. A repaired proposal keeps the model's own crash log
(`reproduce.0.txt`) and records what the reruns cost (`repair_cost`: reruns, wall and CPU seconds); recorded edits that no
longer fit their reply are "not scored", a fault of the record, not of the idea. The threshold, the 800 and BEST are unchanged. The
count fails closed (invalid) where the first version of a result cannot be known: a shallow clone, a result whose adding
commit the log does not show, a missing object. Known gap: a batch whose propose job dies before its replies are uploaded
leaves no record, so its proposals are not in the cohort; both arms are assigned within a batch, so such a loss is not
expected to favour either.

**Amendment 2026-12-25, before the first toss (GPT's review #237 of #699 and #700).** Sized from what a proposal actually got
since the second model came (#758, 2026-12-24 01:39Z to 12-25 00:00Z, proposals branch): 186 slots assigned in 62 batches, 108
scored (58%), 44 valid; per batch 0, 1, 2 or 3 of 3 scored in 14, 11, 14 and 23 batches; gain per assigned proposal mean 0.18,
SD 0.34; correlation within a batch 0.19 for the gain and 0.45 for being scored. With those numbers, at 80% power under the
2-standard-error rule, the smallest difference found per assigned proposal is 0.050 at 800 a arm (8 days at 186 slots a day),
0.041 at 1,200, 0.035 at 1,600 (17 days) and 0.032 at 2,000. The cohort becomes the first **1,600** assigned to each arm, and the
floor **640 scored** in each arm (40%): the 1% quantile of the coverage those batches give at 1,600 is 55%, so ordinary failures
leave margin and an outage like 2026-12-19..21 makes the trial invalid. One day of data: if coverage or the variance moves far
from these before the cohort fills, a new amendment says so before the count is read. The standard error that decides is the
larger of the one with proposals taken as independent and the one with batches (`prop-<run>`) as the units, since a batch's
slots share an outage and a model order. Every slot's task, arm, the sha256 of the history text it could be shown (in both
arms) and this policy's name are written and uploaded before the batch's first call (`propose.py --assign-only`,
`manifest.jsonl`, one `assignment.json` a slot); only results assigned under this policy enter the cohort. A slot the batch
never answered is rebuilt from the manifest and recorded as not scored, "no reply recorded" (during its call, or before it),
and counts 0 against its arm. The record job keeps each run's first manifest (`proposals/manifests/<run>.jsonl`); a batch with
no manifest at all gets a line in `proposals/lost.jsonl`, reported beside the verdict. Each result keeps its proposal's own calls in order (model, status, latency, tokens), the
second model's included. Reported beside the verdict, never deciding it: gain per model call, calls, model seconds and repair CPU
seconds per arm (failed repair reruns included), slots lost before their call, and which model gave the reply against which was
tried last. No result is dropped or chosen by model.

**Amendment 2026-12-25, later still, and 2026-12-26, before the first toss (GPT's reviews #248 and #255): the denominator is
what the ledger reserved, and no reserved slot may be unknown.** A slot that never reaches the proposals branch is not in the
cohort, so a cohort could look complete while assigned slots are unknown. The slots the ledger reserved
(`ledger: propose-<run> reserves nvidia:N,...` on `worker-runs`, which the record job cannot rewrite) for every batch from the
cohort's first to its last are the denominator. A reserved slot with no record under this policy is unknown, and so is every
slot of `lost.jsonl`. One unknown slot makes the trial invalid: its arm, task and outcome are not known, and no assumed split
or gain cap bounds them (GPT #255 showed a "worst case" with half in each arm was not one). Of 1,103 batches and 3,309 slots
reserved 2026-12-15..25, all were recorded. Also invalid: the ledger not readable; an unreadable line in `lost.jsonl`; a batch
recorded under this policy that the ledger reserved no or fewer slots for (a ledger rebuilt, compacted or reworded). A
reserved slot counts as recorded only by a readable first-committed result for that very slot (0..n-1) whose own arm agrees
with its assignment and, where the batch's manifest was kept, whose slot, task and arm are the ones the manifest fixed (GPT
#268); anything else is unknown, and a trial record that repeats a slot, is named for another folder, or names a batch
or slot the ledger did not reserve makes the trial invalid. A reserved batch is set aside as another rule's (a dispatch from another branch) only if every
slot it reserved has a readable first result with no assignment, since this trial's code writes one for every slot, and
no manifest was kept for it and no lost.jsonl line under this policy names it (either proves the batch was assigned,
GPT #279; amended 2026-12-26 after merge, a reporting change only: such a batch already made the trial invalid); a folder
alone, a result short, or an assignment of any rule, even unreadable, leaves its slots unknown. An unreadable manifest makes
the trial invalid. The record job rebuilds lost slots from whichever copy of the manifest
arrived, and its step is tested end to end against a local origin for every way the artifacts can arrive. While the cohort fills,
the proposer runs only from main (the chain and keeper.yml dispatch `--ref main`): a batch dispatched by hand from another
branch whose code writes another policy, or one cancelled before its record job, leaves its reserved slots unknown and makes the
trial invalid.

## Measures, fixed now
Over the first 20 proposals:
- **valid**: extracted, compiled in the jail, trained twice to identical weights, and dev accuracy above the floor
  (majority) by at least 3 SE;
- **valid rate** per task and overall, with a 95% Wilson interval;
- **beats a baseline**: dev accuracy above label-linear by more than 2 paired SE;
- **free calls per valid candidate**;
- instructions and ns per item of every valid candidate, against the baselines.

## Rules, fixed now
- **Switch rule** (from the design): fewer than 2 valid of the first 20 (below 1 in 10) means the one-call proposer
  is dropped for an agent harness (OpenHands with Nemotron, bench-proven) before more runs.
- **Keep rule**: at least 2 valid of the first 20 keeps the one-call proposer running, with the same measures
  reported per batch.
- No proposal enters `runner/candidates/` on `main` without a separate check by Claude or the owner (code from a model).

**Amendment 2026-12-22 to step 3: a crash with exactly one right fix is repaired by rule.** 444 of the 5,655 answered proposals
stopped on one numpy slip, `W[np.arange(d), X.T]`, before anything about the idea could be measured. The error names the two
shapes, so there is one way to read the line, and `known_fix.py` makes that edit and runs the program again (at most 8 edits,
no model call); it fits 409 of the 444. It edits only when that error is the one that ended the run, only the indexing
`W[np.arange(..), Y]` itself on the line of its own traceback, and nothing if anything else on that line may index with
arrays (2026-12-23: of the 419 saved replies the first rule fitted, this one makes the same edit on 414 and none
elsewhere). The model's reply is kept as it was; the edits lie beside it in `fixes.json`, each pinned to the sha256 of the text
before and after it, and `extract.py` applies them for every reader and fails if one does not replay exactly. The result
says that a proposal was repaired (`fixes`, `after_repair`), so repaired and unrepaired outcomes are counted apart, and so
does the leaderboard. Validity,
the front and every comparison are judged on the program that ran. Both arms of the comparison under "How" get it alike, so the
hint about this slip in the history text can only show in the programs the rule does not fit. Tried on 48 drawn at random,
with made-up data and outside the jail: 35 then trained. Whether they are valid is not measured; of the proposals that ran
to a score so far, 93% are. Check, fixed now: as soon as the leaderboard counts 20 repaired proposals or more, at least 4 in
10 of them are valid, or the rule goes.

## Forecasts (Claude's, for later calibration scoring)
- At least 2 valid of 20 (keep rule): p = 0.7.
- Overall valid rate at least 0.4: p = 0.35.
- At least one valid proposal beats label-linear on some task: p = 0.4.

## Not claimed
Anything on the test split; anything about models other than Nemotron 3 Ultra on NIM; agent harnesses.

**Amendment 2026-12-02 (P5d): the best known method per task.** On text's sealed test split the loop's best proposal
held above every family but an interpolated modified Kneser-Ney reference beat it by 4.4 SE
(`runner/results/2026-12-02-p5d/`). From now on, where `judge.py`'s `BAR` names a task's best known method (text:
`label-kn`), `propose.yml` scores it beside each proposal, the prompt asks to beat it, and the result and leaderboard
record `beats_bar` (above it by more than 2 paired SE). Validity and `beats_linear` are unchanged.

**Amendment 2026-12-22: a call the provider did not answer is not a proposal.** Of 8,567 records on the `proposals` branch
(f45668ee), 2,708 hold no model reply, only a provider error, and 2,029 of those are one unbroken run (2026-12-19 15:49Z to
12-21 08:07Z, 677 workflow runs: "DEGRADED function cannot be invoked"). They were scored as proposals without a program, so
they lowered the valid rate and filled `arms.py`'s windows with misses: on 12-21 it retired all four tasks and stopped. The
same record without them gives four active tasks (anomaly's last gain is 12 answered proposals before the outage), and the
12-16 `SWITCH` becomes `KEEP` (1 hit in the last 1,000 answered proposals). From now on such a call is `not scored`, the class
this plan already keeps for failures of the scoring job; old records are read that way and not rewritten. After two batches
with no reply at all the next one waits (30 minutes, doubling, at most 5 hours). An answer without a usable program, or cut off by
the model's own output limit, still counts against the proposer. Nothing else changes: validity, the front and the window rule
are as before.

**Amendment 2026-12-24: a second model for when the first gives no answer.** The proposer had one model on one free host. From
2026-12-19 15:55Z to 12-24 00:45Z it had answers for 13.6 of 105 hours: 40 hours of "DEGRADED function"; 38 hours in which nobody
asked, because the arms had stopped on those errors (amendment 2026-12-22); then from 12-23 12:11Z cut streams and one 503, and from
22:09Z 404 "Function not found", on NVIDIA and through OpenRouter alike (probe run 51475813495). From now on a proposal that one model leaves without an answer goes to the other, as long as the batch keeps one full
wait for each proposal after it (about 41 minutes at most, 30 before). The second is GLM-5.3 Flash (same host and key, low reasoning
effort). A model that gave no answer goes to the back for the next proposal; each batch starts with Nemotron 3 Ultra. Every result
names the model that wrote it.
GLM-5.3 Flash is a first guess. It answered three short probes on this host, but only 1 of 12 worker calls on 12-10 (not streamed, at
full effort). Another chat is testing which free model should stand in, on the proposer's own prompts; its result decides. If
that test does not come, the switch rule above holds for it, fixed before its first answer: with fewer than 2 valid of its first 20
answers it goes. No script applies that rule yet; the model's name in each result lets anyone count. Nemotron's valid rate for comparison: 0.58 of 5,824 scored answers (optdigits 0.80, anomaly 0.57, text 0.50, adult
0.43). Twenty answers cannot show which model finds more that is new; the front shows that, as for every proposal.

**Verdict 2026-12-25 on the second model, by the rule fixed on 12-24: it stays.** From 12-24 01:42Z to 23:33Z GLM-5.3 Flash answered 104
of 156 calls; the other 52 ended with status 504 after 300 s. 6 of its first 20 answers were valid programs, and the rule asked for 2.
In all 24 of the 104 were valid. Its best on anomaly's dev split has 0.9815 (33,004 instructions per item); the best before was 0.977
(11,079). The other chat's test could name no winner. PR #763 would have replaced the model after its first batch, which had no answer.

**Amendment 2026-12-25: a program that only lacks M_PI is compiled with it.** 22 of those 104 answers died in the compiler on that one
constant, which `-std=c11` hides, and were recorded as "dev.json missing". 26 older ones had died of it too: of 8,919 replies 61 use
M_PI without defining it, and none of them ever got a valid score. `runner/jail.py` now compiles such a program once more with the
constant given and says so in the log. A program that compiles without it is compiled exactly as before.

**Amendment 2026-12-25, later: a third model, on another host (owner: "good to have both").** GLM-5.3 Flash stays second by its
verdict above. Both it and the first model are on NVIDIA's host, and from 12-24 01:42Z to 23:33Z 52 of GLM's 156 calls ended with
status 504 after 300 s. When neither answers, Nemotron 3.5 Super VL, free on OpenRouter, is asked, at low effort (at full effort it
spent all 16,000 tokens on reasoning, run 51481131551). It answered all 91 calls that the ledger had for it from 12-10 to 12-24, 82 of
them with a text; it has never written a proposal. Only `:free` models are sent to OpenRouter (`engines.compat_call` refuses the
rest before any request, since that account holds credit), and its key is given to the call step alone. Each batch reserves one
OpenRouter call per proposal beside the NVIDIA ones; the record job releases what was not used (the pool's cap is 500 a day, about
100 used a day on 12-22..25). The batch still keeps one call time limit for each proposal still to come and one to spare, so the
job fits its 45 minutes. Fixed before its first answer: fewer than 2 valid of its first 20 answers, or 10 calls in a row without
an answer, and it goes; Qwen4 35B is next. The model that wrote each reply is in its result.
