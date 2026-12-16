<!-- recorded_by: author:claude-opus-5-5 (claude.ai chat, The Forge project) · when: 2026-12-16T05:30Z, corrected 06:50Z · kind: analysis (read-only; no code or queue changed) -->
# Paid OpenRouter key outage vs code-worker verified passes

Question: is losing the paid OpenRouter fallback (HTTP 403 on every call since 2026-12-12) the main cause of the drop in free code-worker success?

Data (fetched 2026-12-16 05:16Z): worker-runs:ledger/calls.jsonl (12,336 calls), pilot/lgn-20261115:audit/2026-11-17/queue.json. Run outcome and verified pass from worker/provenance.py classify_worker_runs at main b40b3451a (PR #542). Windows: BEFORE 2026-12-01..12-11, AFTER 2026-12-12..fetch.

## Rule (written before computing)
(a) >= 80% of openrouter_paid calls fail AFTER and >= 50% succeed BEFORE; (b) code-run verified-pass rate drops >= 10 pp with the 95% Wald interval excluding 0; (c) share of BEFORE verified passes with a successful paid call >= drop / BEFORE rate. holds = all three; fails = (b) fails; otherwise partial.

## Result: holds by the rule, but fragile
| | BEFORE | AFTER |
|---|---|---|
| openrouter_paid calls | 224 ok / 36 failed (86% ok) | 0 ok / 90 failed (88 x 403) |
| code runs | 258 | 59 |
| verified passes | 34 (13.2%) | 1 (1.7%) |
| passes with a paid call | 32 of 34 | 0 |
| ok calls by model | groq gpt-oss-120b 268, paid deepseek-v4.1-flash 209, nemotron-3-ultra 199 | nemotron 109, groq gpt-oss-120b 58 |

(a) 100% fail AFTER, 86% ok BEFORE: true. (b) drop 11.5 pp, CI [6.2, 16.8]: true. (c) 94% vs 87% needed: true.

## Independent review (separate Haiku agent) — limits
- Censoring: 2 AFTER runs are unconfirmed PRs (K250 #538, K253 #539, waiting on the owner). If one passes, the drop is 9.8 pp and (b) fails; the verdict flips to "fails" by the letter of the rule.
- (c) is weak: 69% of all BEFORE runs made a paid call. Better reading: BEFORE pass rate was 18% (32/178) for runs with a paid call vs 2.5% (2/80) without. Free-only success is about 2-5% in both windows. Correction (06:50Z): the static coder chain in router/slots.py puts the paid DeepSeek filler FIRST, so this is not a fallback-only effect; runs without a paid call are mostly those where the paid call was not reserved or failed.
- Selection: 51 of 59 AFTER runs sit on items later closed by the drain script (102 of 258 BEFORE). filed_at is null on 204 of 259 code items, so the size/mix confound check could not be done.

## Cost side (ledger usage.cost)
openrouter_paid spent $2.61 in total since 2026-11-25 in the Forge's own calls; BEFORE window $1.33, about $0.04 per paid-assisted verified pass, about $0.12/day. Cause of the 403 (owner, 2026-12-16): the shared $10 OpenRouter credit ran out, mostly on an interactive Claude session through OpenRouter outside the Forge. Owner intends to add $5-10 later; a separate, capped key for the Forge would keep chat use from starving the workers (owner-only: credentials, spend).

## Next
- Owner-only (spend): restore the paid fallback, or use existing credit (Anthropic key for Haiku 5.5 at about $0.004 per coder call at the median 10.4k in / 6.3k out tokens; or the Cerebras/Gemini/xAI pools already wired with caps) via queue item S1-08, with code review on a different model family.
- Re-run this script after K250/K253 resolve; replace (c) with with/without-paid pass rates by slot in any rerun.
- Correction (06:50Z): `guard_blocked` is NOT edits on guard paths. In worker/transitions.py it means a script guard or the code reviewer refused every edit; of the 142 guard_blocked run records, the ones with reasons are almost all code-reviewer rejections. It is 138 of 591 code runs (14% of all worker calls) and belongs with code-quality losses, not with the splitter.
