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
