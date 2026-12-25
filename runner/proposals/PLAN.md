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
