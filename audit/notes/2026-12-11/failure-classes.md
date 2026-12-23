# Which worker failures carry information, and which are waste (queue Q100)

Owner's question, 2026-12-11: is a low pass rate a problem, or the system working through no's to reach yes's; and is a model the best tool for each step?

## Method, fixed on 2026-12-22 before any count by class
What was seen before this was written: the wording of the recorded reasons and how often each wording occurs in the queue. The classes below were chosen with that in view. No attempt had been put in a class, and no draft, test or reading record had been counted for this item.

**Unit.** One attempt: one claim of one item by one `worker-<run>`, or one dispatch of an experiment. Source: the queue's run records, and each run's `result` artifact (draft, test, reading and call records).

**Failed attempt.** It ended as failed, guard_blocked, no_claims, budget, invalid or lost, or as a PR that was refused or closed later. A PR that is still open is left out.

**Class.** The step at which the attempt ended.

| Kind | Class | Script rule |
|---|---|---|
| all | no_reply | the coder, reviewer or reader gave no usable reply, or its allowance was spent |
| code | not_applied | the reply holds no edit that can be applied: search text not found exactly once, a cut-off block, a wrong file, no change, nothing at all |
| code | script_refused | the edit applies and a script refuses it: undefined name, syntax, size limit, no test, only a test |
| code, doc | reviewer_refused | the reviewing model says reject |
| code | tests_failed | the change passes both and the tests fail |
| code, doc, research | pr_refused | a PR was opened and later refused or closed |
| code | stale | a file changed while the attempt ran |
| research | filter_failed | the relevance filter failed its own controls or its request |
| research | no_source | no source on the topic |
| research | quote_failed | the reader made claims; none passed the word-for-word check |
| research | checker_refused | claims passed that check; the second model kept none |
| research | reader_none | sources on the topic were read; the reader found no claim that answers |
| experiment | invalid, lost | the run gave no verdict |
| experiment | answered_no | the run gave a verdict, and it is no |

**Informative.** `answered_no`; `reader_none` (weak: it says something about these sources only); and any attempt after which its item was closed or changed because of what the attempt showed. Everything else is waste.

**Check of the script.** 40 failed attempts, drawn at random with a fixed seed, are labelled by a separate agent that sees the records and the table above but not the script's class. The script counts as right on an attempt if both name the same class. The item asks for 17 of 20; here that is 34 of 40. The same agent says for each attempt whether it is informative. A free model was not used: this session holds no key for one, and the item allows script plus hand sample.

**Decision, as fixed in the item on 2026-12-11.** Every wasted class with at least 10% of the failed attempts and a deterministic fix becomes a code item before any model is swapped. The measure of the worker becomes cost per informative outcome (a result or a merged change), not pass rate. If informative no's are at least half of the failures, record that and close.

**Periods.** All attempts since 2026-11-18, and those since 2026-12-12 apart. The rule is applied to the second period: earlier fixes changed the first (PR #488 and others), and a class that has gone needs no new item.

## Result (2026-12-22; commit b64f12ff8 holds the method alone)

**Answer.** Almost none of the worker's no's carry information. Of 1,158 attempts since 2026-11-18, 1,156 are settled: 217 ended in a merged change or a verdict that holds, 939 failed. One of the 939 is an experiment that answered no; 80 more (8.5%) are research that read sources on the topic and found nothing, which says something about those sources only. The low pass rate is not the search working. The rule's other branch (half of the failures informative) is far off.

**Check of the script.** The separate agent (Claude Sonnet) named the same class on 39 of 40 attempts; 34 were needed. It called 35 uninformative, 4 weakly informative and 1 informative. It saw a remedy without a model for 23 of the 40: a lookup 7, a fixed rule 6, waiting or trying again 10.

**Where attempts end.** Failed attempts, share of failed attempts, tokens in the run's own call record.

| Kind | Class | All (939) | Tokens | Since 12-12 (244) | Tokens |
|---|---|---|---|---|---|
| code | pr_refused | 192 (20.4%) | 6.34 M | 57 (23.4%) | 2.11 M |
| code | reviewer_refused | 166 (17.7%) | 6.58 M | 35 (14.3%) | 1.82 M |
| code | tests_failed | 141 (15.0%) | 5.28 M | 56 (23.0%) | 1.93 M |
| code | script_refused | 92 (9.8%) | 3.61 M | 35 (14.3%) | 1.15 M |
| code | no_reply | 37 (3.9%) | 0.88 M | 21 (8.6%) | 0.36 M |
| code | not_applied | 29 (3.1%) | 1.43 M | 8 (3.3%) | 0.28 M |
| code | not_started, landing_failed | 20 (2.1%) | 0.15 M | 0 | |
| research | reader_none (weak) | 80 (8.5%) | 0.27 M | 8 (3.3%) | 0.03 M |
| research | checker_refused | 73 (7.8%) | 0.49 M | 6 (2.5%) | 0.02 M |
| research | filter_failed | 47 (5.0%) | 0 | 5 (2.0%) | 0 |
| research | quote_failed, no_source, no_reply, pr_refused | 46 (4.9%) | 0.19 M | 4 (1.6%) | 0.02 M |
| experiment | invalid, lost | 13 (1.4%) | 0 | 9 (3.7%) | 0 |
| experiment | answered_no | 1 (0.1%) | 0 | 0 | |
| doc | reviewer_refused, landing_failed | 2 (0.2%) | 0.01 M | 0 | |

**Cost per informative outcome** (merged change, or a verdict either way): 131,000 tokens over all attempts, 243,000 since 12-12. For code alone 288,000 and 312,000 a merged change; 93 of 770 code attempts landed (12%), 27 of 239 since 12-12 (11%). By the model that wrote the code: free Nemotron 24 of 390 (6%), paid DeepSeek 60 of 265 (23%), paid Haiku 9 of 42 (21%). The tier's own calls are not in these numbers.

## The rule applied: classes of at least 10% since 12-12, and what removes them without a model

| Class | What is inside it since 12-12 | Fix without a model | State |
|---|---|---|---|
| pr_refused 57 | 48 refused by the tier's model. 15 of the 48 gave as a ground that a test would fail or had not been run, or that a name was not shown to exist, where the tests had passed and the name exists (6: the only ground). 13 more had a fault a lookup finds: the named helper not used, a key or a path that does not exist, no test | Look the facts up; give defects to the coder and facts to the judge | `change_facts.py`, PR #718. The facts for the tier missed the rule of their test (3 of 4 approvals) and were left out; `router/review/q100-facts/RESULT.md` |
| tests_failed 56 | 22 experiments without PLAN, run or rule; 7 with a name, import or call that a lookup settles; 5 on one test that asserts what the item changes; 22 other | Contract line in the splitter; lookup; name the failing test to the next attempt | #627 (none since 12-19); PR #718; #695 |
| script_refused 35 | 27 over 80 changed lines and refused after their one repair (10 of them ended at 81 to 90 lines); 7 without a test | None that is safe: the limit has a source, and the draft's text is not kept, so nothing could be replayed | open, see below |
| reviewer_refused 35 | 22 whose tests failed too; 13 whose tests passed. Over all periods 27 of 166 named a missing name or import or a failing test, and the same run's tests had passed | Facts above the diff | PR #718, switched off until the free test in `router/review/q100-facts` says adopt |

Also found: 21 drafts on 2026-12-10/11 were refused because a package was missing where the tests ran (`No module named 'yaml'`). Nothing compared with main, so each counted against its item. `code_job.main_fails` (same PR) runs the failed test files without the change.

**Read by the author alone:** the split of the 48 tier refusals into 15, 13 and the rest. The reasons are in the queue's run records.

## What this does not show
- That the fixes raise the share that lands. The replay shows what the lookup would have found, not what a coder or a judge would then have done.
- Why free Nemotron lands 6%. The first draft was clean by script in 120 of 218 attempts since 12-12, and 18 of those landed (15%).
- Size: 77 first drafts since 12-11 were over the limit; 49 came back within it after the repair, 8 of them with a new fault; 6 of the 77 landed. Whether a second repair, or cutting the item at once, is cheaper is not known. From PR #718 on, `draft.json` keeps the refused edits, so that this can be replayed.

## Added 2026-12-23, after a review of the lookup
- The first version of the lookup named a defect in 44 of the 499 refused or failed drafts. After a review, and checked against
  real imports, it is 85, still none of the 93 merged ones: `audit/notes/2026-12-22/change-facts-replay.md`.
- **More exact on refusals whose tests had passed.** Of the reviewer's 27, one named a real fault (K63, run 45407222130: `x` is
  another function's variable, and the tests never reach it); for the other 26 the lookup finds nothing that supports the ground.
  Of the tier's 15, one draft had a real fault that the refusal did not name (K347, PR #615: the runner could not have loaded it).
- Of the 22 experiments without PLAN, run or rule, the lookup now names every one before a review.
