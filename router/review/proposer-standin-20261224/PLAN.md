# Which free model stands in for the proposer? (plan, committed before any call)

Written 2026-12-24 by Claude Opus 5.6. The commit time is the registration time.

## Why
`runner/proposals/propose.py` has one model, Nemotron 3 Ultra on NVIDIA NIM. It has answered HTTP 404 since 2026-12-23
22:09:48Z. OpenRouter's own account gets the same 404 for the same function (router run 51475813495), so the key is not the
cause. An earlier outage (400 "DEGRADED") ran from 12-19 16:09Z to 12-21 08:08Z at least, 2,037 calls; the loop then stood still
until 12-22 22:35Z. From 12-16 00Z to 12-24 01Z the proposer had an answer in 82 of 193 hours; 19 of the others were its own
`SWITCH` stop of 12-16 (worker-runs `ledger/calls.jsonl`).

## Question
Which free model writes valid programs from the proposer's own prompts often enough to stand in?

## Outside evidence, frozen now
| candidate | where | published |
|---|---|---|
| nvidia/nemotron-3.5-super-vl-120b-a12b | NIM (same key) | SWE-bench Verified 71.1, Terminal-Bench 2.1 60.7, LiveCodeBench 88.2 (maker; Ultra: 70.7, 56.4, 89.0). Artificial Analysis, October: 26, Ultra 23 |
| z-ai/glm-5.3-flash | NIM (same key) | engineering and coding percentile 24 in the repo's daily ranking of 12-23 (Super VL 6) |
| qwen/qwen4-35b-a3b | NIM (same key) | 21 in the same ranking |
| thinkingmachines/inkling-2-small | NIM (same key) | 31 in the same ranking |
| recursive/flint-v1.1:free | OpenRouter | SWE-bench Verified 76.6, Terminal-Bench 2.1 64.5 (maker) |
| z-ai/glm-5.3:free | OpenRouter, free until 2027-01-07 | none looked up |

Left out: moonshotai/kimi-k3.1-pro, stepfun-ai/step-5-preview and minimaxai/minimax-m3.1-flash rank higher or level but did not
answer the last two probes (504 or 180 s without an answer).

## How
- Prompts: the four files here, byte for byte what `propose.py` builds on main d0b0d070b (`--dry`). The anomaly prompt is the one
  the loop has sent since 12-22 22:35Z (sha256 efb9dd1f03...).
- Calls: `review.yml` on this branch, code unchanged: 16,000 output tokens as in the loop, one request, no stream, cut at 180 s
  (the loop streams and waits 600 s, so a slow model looks worse here than it would there).
- Scoring: `extract.py`, `run.py reproduce`, `run.py evaluate --split dev --rounds 3` and `judge.py one`, unchanged, in the jail.
  Control done before this plan: a recorded proposal (prop-51326725716-2) scored here gives the recorded 0.942 at 6,609.64
  instructions per item.
- Steps: (1) one anomaly prompt for each of the six; who gives no answer in 180 s gets one more try, then is out.
  (2) seven more anomaly prompts for each one left. (3) the best two on NIM and the best one on OpenRouter get four prompts each
  of optdigits, text and adult: 20 answers in all. Best = most valid programs per call, a call without an answer counting as
  not valid; ties go to more programs better than label-linear, then to the shorter median time.

## Baseline (recorded, not run again)
Nemotron 3 Ultra: on the identical anomaly prompt 162 answers, 91 valid (56%), 52 better than label-linear (32%). Last 300
answers per task on earlier prompt versions: optdigits 79% valid and 30% better, text 32% and 8%, adult 41% and 14%, anomaly 59%
and 34%. For the mix above that is about 10.8 valid and 4.8 better of 20.

## Rules, fixed now
1. `runner/proposals/PLAN.md`'s own rule: fewer than 2 valid of 20 means the model never writes for the loop.
2. The stand-in on the key the loop already has is the NIM candidate with the most valid programs per call.
3. An OpenRouter candidate that passes rule 1 is reported as the second step of the chain, because both outages since 12-19 were
   NVIDIA's. It needs the owner's yes (a key in `propose.yml`), so this test only reports it.
4. "Better than Nemotron 3 Ultra" is said only if valid or better-than-linear on the identical anomaly prompt differs from the
   162 answers by at least 2 standard errors.

## Forecasts (Claude's)
- Answers step 1 within 180 s: Super VL 0.9, Qwen4 0.85, Flint 0.85, Inkling 0.75, GLM-5.3 0.6, GLM-5.3-Flash 0.55.
- At least one NIM candidate reaches 10 valid of 20: 0.6. No NIM candidate passes rule 1: 0.04.
- The best OpenRouter candidate has more valid programs than the best NIM candidate: 0.55.
- Any candidate is better than Ultra by rule 4: 0.25.

## Not claimed
How the models do with streaming and 600 s; hits on the front (Ultra's rate is about 1 in 324 answers, so 20 answers cannot show
one); anything about models other than these at these settings.
