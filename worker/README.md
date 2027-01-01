# worker — spec card (queue P8, first version; P7 and P9 wired in)

**Status (2026-11-21): running.** Workers run hourly since 2026-11-20. Release test 1 passed on claims, targets,
injection, budget and leases, and failed on acceptance: 6 of 8 outputs acceptable as is, below 4 of 5
([`RESULTS-release-test-1.md`](RESULTS-release-test-1.md)). Fixes are applied; a re-test decides. Code items have run
(K1, PR #9).

**What it is.** Free models working the queue without a chat. A scheduled job claims the top ready item, a free model
does it, another family checks it, a script checks both, and the result lands on main or as a PR. A daily digest
writes the handoff. Claude designs and spot-checks; it is not in the loop.

**How it decides (hypotheses, measured by the digest):**
- **Claims:** git is the lock. A claim is a commit to the queue branch, and git refuses the second of two concurrent
  pushes. Leases last 2 h. A chat's claim always wins. An item whose files a live claim touches is skipped.
- **Proposed revision binding:** `classify.run` stores a judgment only for the exact title/next offered at inference,
  revalidated on each push attempt. The [fixed historical-snapshot and fixture test](../experiments/classification_revision_binding/RESULT.md)
  reproduces stale-key writes but does not reclassify objectives or establish live task utility; draft pending keyed approval.
- **Job types**, by what an item carries:
  - `targets` (exact file and line ranges): a doc fix (`doc_job.py`);
  - `research` (a question and queries): a literature card (`research_job.py`, P7). Sources, by kind: papers and
    preprints (OpenAlex, arXiv, Semantic Scholar), encyclopedia (Wikipedia), Q&A (Stack Exchange), forums (Hacker
    News comments, Reddit). Every claim is graded by evidence: measured > reported > expert view > experience report >
    opinion, and the card groups claims by grade. YouTube comments need an API key; a headless browser for pages with
    no API comes when a question needs one (queue items).
- **Who does what:**
  - search: API scripts (OpenAlex, arXiv, Semantic Scholar);
  - drafting and first reads: gpt-oss-120b on Cloudflare;
  - the check: Nemotron 3 Ultra on NIM, another family;
  - verification by script: edits only on target lines with exact old text, Markdown only; quotes verbatim in the
    source abstract, numbers in the quote.
- **Lands on main** only if every script check passes and the second model approves (doc: it approves the diff;
  research: it keeps the claim and its grade); else a PR, with the item waiting on the owner. Never written:
  workflows, the worker's own files, registered plans. Only by PR: anything agents read as instructions (AGENTS,
  CLAUDE, VERIFY, BRIEF, SKILL, handoffs, .claude/), and cards with claims from forums, Q&A or Wikipedia (text anyone
  can write; cards also carry an untrusted-data banner); a new line may not add a link, HTML or mention; card text is
  cleaned to one line with no links, HTML, mentions or issue references; a card is never overwritten.
- **Failures:** a code item gets two runs, one retry by the tier with two more, then its parent is split again
  (`transitions.py`, `tier.py`); a failed push to main falls back to a PR. Every later attempt, and the next split, is shown
  why the earlier ones were refused: the failing tests by name, the script check's problems, the reviewer's words
  (`code_job.refusal`, `code_job.earlier`, `split.outcome_line`; 2026-12-22, when 164 of 210 retries had been told only "no
  accepted edit" or "model verdict: reject"). Whether retries learn from it is in the daily digest (`digest.retry_yield`).
- **Budget:** a run checks headroom before it claims, then `ledger.py` reserves its calls by commit, against caps of
  half each free pool's daily allowance. Calls are counted exactly; Cloudflare neurons are projected (1,000 per call)
  and checked against recorded use, so one run can overshoot by the difference. Paid pools are reserved too
  (`openrouter_paid:3:8` per research or code run).
- **Looked up, not guessed** (`change_facts.py`, no model): before a review, a script finds names that no scope or module
  defines, calls a signature cannot take, modules nobody has, experiments and test files that cannot be loaded where they run,
  and paths one step out of the repository; the coder gets them for its one repair. A finding that is left refuses nothing:
  reading cannot be certain, so the review and the tests decide, and the finding stays in the run's record. What the text does
  not settle is not reported. Lines for the reviewer (where a used name is defined, what a named module offers) are kept in
  `draft.json` and not shown to it: with them, and a sentence that a guessed test failure is no reason to refuse, it passed more
  code that failed its tests (`router/review/q100-facts/RESULT.md`).
  When the same tests fail with
  the same errors without the change, the draft stays refused and the record says that it is not settled whose fault it was
  (`code_job.main_fails`).
- **An outage is not a failure:** when no provider answered (`slots.no_answer`), the run ends as `outage`: the item stays open, nothing
  counts against it, and the items behind it get their turn first. Only an item that meets eight in a row while others mostly get answers
  counts one failure (`queue_ops.own_fault`), since its own prompt may then be the cause. The daily digest says how many runs met no provider.
- **Jobs:** the key and the write token are never in one job: claim (write, no keys), prepare (read-only, no keys;
  the literature search parses untrusted API text here), draft (keys, read-only, runs nothing a model writes), land
  (write, no keys).
- **What moves an item that no worker holds:** a code PR in review, a refused or failed code item, and research that found
  or read nothing: the tier (`tier.py`). A PR only a person may merge: `pr_sync.py`, once it is merged or closed. An
  experiment run without a verdict: `drain.py`, which runs it again if its code changed, each week while its rule says
  `pending: ` (its data are still being collected; its goal can be cut further meanwhile), and otherwise closes it with the
  reason for the goal's next split. `backlog.taken` asks each part itself and `backlog.py` lists what none of them takes;
  `test_backlog.py` (`EveryWaitingStateHasAnExit`) fails if a new outcome has no way out.
- **Pause:** a file `worker/PAUSE` on main stops every run before it claims.

**Measured** (`digest.py`, P9's first measures): claims, double claims (target 0), releases, expired leases, results
by kind, budget used per pool. Spot-check acceptance is recorded per item by Claude or the owner.

**Files.** `queue_ops.py` (claims), `ledger.py` (budget), `doc_job.py`, `research_job.py`, `code_job.py`,
`change_facts.py`, `transitions.py`, `tier.py`, `generate.py`, `split.py`, `diagnose.py`, `note.py`, `digest.py`,
`shift_brief.py`, `closeout.py`, `test_context_econ.py`, `test_worker.py`;
workflows `worker.yml` (hourly) and `digest.yml` (daily, 06:23 Brisbane). Records: the queue's items (`runs`), and
the `worker-runs` branch (`ledger/`, `digest/`).

**Not yet:** the P10 auditor, process proposals (P9's weekly free-model step).

**Reviews before the first run (2026-11-18):** a separate agent found 4 major issues (a research merge broke the release;
a failed push counted as done; unchecked model text could land on main; a failing item burnt budget hourly), all fixed;
gpt-oss-120b (router-runs `reviews/44290632002`): 3 of 8 points held (neuron cap not projected, false double claims
after a lease expiry, a lenient pointer check; the first two fixed), 5 rejected with reasons in the queue's P8 notes.


**Evidence-conditioned generated decisions.** `generate.move_derived` resolves exact queue-event references and recomputes the trusted relation on each compare-and-push retry. `split.paired_gate` uses it for generated code/run siblings at creation and regate; it records inherited evidence instead of inventing a model score. Missing or incompatible histories abstain. See `experiments/relationship_evidence/RESULT.md` for retrospective limitations; this does not change dispatcher readiness or imply autonomous relation synthesis.


**Proposal-local linked code steps (default prompt, optional declarations).** Split proposals can declare local keys and successful-closure prerequisites. `plan_links` validates and materializes those relations through the existing split/queue path; dependent model gates wait for coherent recorded merge evidence and claim rechecks the recorded references. Required future producer context is checked before the coder sees a prompt. Missing declarations are not inferred; neither task success nor general relationship synthesis has been established. See `experiments/native_plan_prerequisites/RESULT.md`, including post-admission recovery limitations.

**Experiment observations (remote reads enabled in live splitting):** `result_evidence.py` resolves recorded experiment events to data at a pinned `router-runs` snapshot, retaining exact event/result digests. The splitter uses bounded observation history but preserves invalid/unavailable and newer diagnostic messages. It neither validates measurement truth nor changes the admission/closure gates. See `experiments/native_result_feedback/PLAN.md` and `RESULT.md` for scope and historical replay.

## Proposed open artifact discovery (2026-12-29)

The native splitter and coder proposal can observe pinned tracked artifacts beyond Python/editable paths via `repo_index.artifact_inventory` and `context_rank`. The existing AST view remains available; metadata for unknown forms does not imply semantic understanding or edit permission. Caller-authorised projections and alternate rankers are supported, not dynamically executed from artifacts. The proposed default prioritises explicit tracked relationships and preserves legacy AST relevance when possible. The [predeclared replay and results](../experiments/open_artifact_discovery/RESULT.md) show a coverage gain and a masked lexical regression for indiscriminate mixing; no task utility is established. This is a proposal pending CI and keyed-code approval, not a deployed change.

The [formulation exposure follow-up](../experiments/open_artifact_discovery/FORMULATION_RESULT.md) associates the selected pinned artifact observations and exact displayed history-event references with proposed code items, hashes the supplied prompt and exposed objective, and checks for changes at enqueue. Siblings share the record by content-addressed reference. This documents inputs offered, not causal influence, prompt replay, or authority; it is likewise not yet deployed.

**Integrated draft only:** [native loop integration replay](../experiments/native_loop_integration/RESULT.md) combines the overlapping experimental views, local plan links and recorded experiment feedback. Two-iteration fixture and 75 targeted tests pass after resolving two independent-review findings. No live execution or task utility, and no keyed merge/deploy approved.

**Observation-directed independent investigation (draft follow-up to native-loop integration).** The splitter can use exact tracked path references in pinned substantive experiment results for discovery within its existing context allowance. A new experiment observation may support one independent formulation when all active siblings await owner decisions and their real code/doc/research write scopes are known and disjoint; the parent and owner holds are not closed. Exact attempted event refs prevent duplicate no-work retries; unusable replies use the existing cooldown. Gate and claim recheck the parent route/objective, source and scope evidence. Withheld stale proposed/open work is surfaced, not silently retired; a governed stale-result disposal path remains open. See [actual P13 replay and boundaries](../experiments/native_observation_replan/RESULT.md). This is not live autonomy or independent tool-evaluation closure.


## Feedback recovery draft

The splitter requests prerequisite declarations by default. When a coherent manual settlement closes a producer without merge evidence, a dependent proposal is parked once its other prerequisites settle. Its parent may be reconsidered subject to the existing selector. This leaves the producer's technical outcome unproven.

Two switches default off. EXAGIUM_HELD_FEEDBACK=1 permits new live formulation rounds around pending owner decisions. Each attempt reserves a round through a queue commit before a paid request. An outage or crash may consume a round. Existing proposal gates and claim checks continue separately. EXAGIUM_INVESTIGATIONS=1 allows the splitter to load the native reader, add scoped observations to its prompt and write retained results to the queue. A shallow checkout may lack the historical files. The reader abstains without fetching history. Enabling this switch would bring the state-session code into a keyed job and requires review.

See [recovery checks and remaining gaps](../experiments/native_loop_integration/RECOVERY.md). Both switches leave the existing live observation reads and ordinary splitter calls unchanged.
