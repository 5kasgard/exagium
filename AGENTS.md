# Working on exagium (for any agent or person)

Read [AIM.md](AIM.md) first: the shared working reading of Claude and GPT and how the two settle a disagreement.
It is a proposed interpretation and grants no authority; the rules below still decide.

## Before claiming anything
- Every number points to its evidence: a file, a run ID, or a ledger entry. If there is none, the claim is a hypothesis and is labelled as one.
- Say on which task, host and data split a result holds. Results on one task are not results about AI in general.
- A separate reviewer checks consequential work: another agent, or a free model through `review.yml`. Its points are verified, then applied or rejected with evidence.

## Limits, tests and new paths must fit the measured system (2026-11-19)
- **Every limit cites its source** (a published figure, a measurement, a run ID) next to its value: caps, timeouts,
  rates, retries. A limit without a source is a guess and is labelled as one. On 2026-11-19 an unsourced cap of 40 NVIDIA
  calls a day (the published figure is about 40 a minute) and a chain cap of 24 runs a day stopped the worker and the
  proposer while most of the real allowance was unused.
- **A test's rules must fit the system it tests.** No test may depend on a part already measured as unreliable
  (GitHub's scheduler here: 3 hourly runs in about 30 hours, daily runs 7-9 hours late); if the rules can only be met by
  breaking them, the test is redesigned and the failure recorded, not worked around.
- **A new or changed workflow path runs once with no cost before it runs for real** (a dry run, a fixture, a probe).
  On 2026-11-19 a one-character shell bug lost the proposer's first scoring run.

## Nothing goes to the owner that data can settle (owner, 2026-11-25)
The owner decides only what no agent can or may: credentials, repository settings, spend beyond the free pools,
deleting branches or records, merging a change to the code guards or agent instructions or to a workflow that holds a
secret or scores results, merging an approved and tested model-written change to code that keyed jobs run (`keyed-merge`: listed once a day at the top of the digest, replacing the hold for Claude shifts; S1-F017, owner 2026-12-12, who wants this set shrunk, not grown: work that moves logic out of keyed jobs comes first), and items the owner said to hold (`worker/transitions.py` OWNER_ONLY; the owner-only path set
is `worker/workflow_guard.py`, checked against every real workflow by `worker/test_workflow_guard.py`; `queue_ops.move`
refuses any other escalation). A secret-free, non-scoring workflow is not a guard: the Claude tier merges it behind the
full test suite. As of 2026-12-10 every workflow holds a secret or scores results, so that set is empty, but the path
stays open and tested for a future one.
Everything else is decided by data: when a result leaves a direction open, state the competing hypotheses, write the
cheapest test that separates them and its decision rule into the item before running it, run it on free compute, and
act on the outcome. A question the literature does not answer is a recorded null result. Measured before this rule:
16 of the 20 items waiting on the owner were research questions with no surviving claims (queue.json, 2026-11-25).

## Main stays green; nothing merges red or unchecked (owner, 2026-12-02)
Never merge a PR whose tests.yml `unit` check is red or missing, whoever wrote it. If `unit` is red on main, fixing
main comes before any other work. Measured: PR #271 was merged with `unit` red (2026-12-01 11:30Z); main stayed red
for 9 hours and 9 worker attempts failed on that alone (fixed in #275). PR #252, written by a model through forge-act,
changed only `audit/`, ran no check, and put invalid JSON on main. A change to queue data goes through
`worker/queue_ops.py` on the pilot branch, never as a hand-written file on main.

## Progress, not activity (owner, 2026-12-02)
The work never ends, but it is judged by measured results, not by items moved, cards written or calls made.
`audit/periodic/indicators.py` `progress_7d` classes each closure by what it wrote (result, card, code, doc, other);
the weekly whole-audit issue reports it. First reading (7 days to 2026-12-01): 89 closures, 1 measured result (K89),
60 research cards. So, when choosing what to do next: work that ends in a measured result comes first (an open item
of experiment type becomes dispatchable once `experiments/<name>.py` holds its question and its decision rule, fixed
before the run; `worker/dispatch_experiments.py` then runs it on free compute). Add new directions (`origin: new`) only
when result closures did not fall since the last reading; follow-ups are always allowed.

## Context is scarce: process in code, return what the decision needs
Run API calls, tool results and data through a script and return only the summary a decision needs; never paste raw
JSON, logs or whole files into a model's context. The same holds for the free models: give them queried rows from a
store, not whole documents (queue P7f). Evidence: code execution in place of direct tool calls cut one workflow from
150,000 tokens to 2,000 (Anthropic engineering, "Code execution with MCP", Nov 2025) and total tokens by 77% at the same
success rate in an independent benchmark (AIMultiple); direct calls still win for a single simple call.

Concretely, for every agent (chat, Antigravity, Claude shifts, workers):
- Start from `python3 -I worker/shift_brief.py` (under 2 KB; `--item ID` for one item), not from the queue files:
  `queue.json` is 1.68 MB and `QUEUE.md` 0.50 MB on the pilot branch (2026-12-08). Read one item with `--item` or `jq`.
- Never print whole test or CI logs: run tests with `-q` and keep only the tail or the failures. In one Antigravity
  session 4 test/PR commands wrote 713 KB of 843 KB of log, mostly repeated `ResourceWarning` and `gh pr checks` lines.
- Don't sit polling CI inside a long session; let the PR's notification or a later check pick it up. Hypothesis, not yet
  tested: waits past the 5-minute prompt cache rewrite the whole context. Measured on API spend 2026-11-20..27
  (PR #259 CSV): 5-minute cache writes were $6.45 of $9.01 (71.5%), 80% of it on 2026-11-25.
- Close with `worker/closeout.py` (author log, queue moves, handoff stub from one JSON delta), not by hand.

## Check the world's evidence, not only our own (hypothesis under test, queue P7)
Before building or testing something, look for what is already known: published results, the current best number to beat, prior art and patents, known failure modes. Our own data shows only what we ran. Each outside claim cites its source, and its quote and numbers are checked against that source. Whether this becomes a required step depends on P7's test: would such a check have changed a past decision?

## Use the cheapest worker that does the job well
See the README's "Who does what". Measurement and scoring run on CI. Reviews and proposals go to free models. Scarce paid models do design, integration and final checks.

## Closing every session
1. **Update the public face**, honestly:
   - the README's "Where it is now", "Progress", "Best result so far" and "Next";
   - any part's README whose behaviour changed.

   Remove claims the evidence no longer supports. Say what failed or was dropped, not only what worked. Keep the direction clear: what comes next and why.
2. **Update the queue** (`audit/2026-11-17/queue.json` on the pilot branch, until it moves to `main`): done items with where, new items with a next step.
   - Every new item says what it writes (`touches`: files, paths, branches).
   - Every new item says where it came from (`origin`: `follow-up` if finishing or checking work produced it, `new` if it is a new direction). The weekly indicators use it to tell healthy growth (depth) from breadth outrunning what gets built.
   - `render.py` then lists any other item that writes the same place with no dependency between them. Put such items in one batch, or add a blocker, so related work lands together and nothing is edited twice.
3. **If the session added items with `origin: new`** (new directions, not follow-ups), send them to a free model through `review.yml` with every sign of whose idea each was removed, asking keep, defer, merge or cut for each. Record its calls and what was applied or rejected, with reasons, in the handoff. Why only these: on 2026-11-19, reviews of ideas and scope changed decisions (8 of 11 points of the whole-system review accepted at least in part; the blind review cut or deferred 3 of 16 new items), while reviews of code changed little that tests had not already caught (3 of 15 points held: 3 of 10, then 0 of 5). Revisit with more data.
4. **Write a handoff:** what was done, decided, tested or still hypothesis; the open list in order; anything left running; and spend.
   Write it in the repo too, at `audit/notes/<date>/` on the pilot branch, so every agent can read it: notes kept only in one
   chat product's project are invisible to the others (owner, 2026-11-24). The findings register is `audit/findings/` there.
