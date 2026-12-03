# Handoff: library chat, 2026-12-02 (chat-claude-2026-12-02-library)

Owner, this chat: broaden the Forge into a library of everything "AI" (parts, models, kinds of problem, methods),
starting nearly complete and growing and pruning on evidence, kept on the record; "follow the data and connectors and
maths and tools"; cheapest tools that do the job well. Plan with the evidence: project doc
claude/forge-library-2026-12-02.md (reviewed by an independent agent; 8 findings, all applied).

## Done (measured, not activity)
- **P11 smallest version built, PR #309** (branch claude/p11-store): store/build.py, query.py, seed.py, README,
  10 known-answer tests; independent agent review, 7 findings, 6 fixed with a test each, 1 rejected with evidence
  (store/gnomon-trial is tracked). P11's first test answered in one query (0.45 s). `unit` green on the PR head.
- **Outside seeds:** 60 problem kinds (Hugging Face's 52 model pipeline tags from /api/models-tags-by-type, OpenML's 8
  task types), fetched by script with source URL and sha256. The Forge's 5 tasks are instances of 5 of them; SAT of none.
- **First reading:** parts fail on different items: text held-out (P5c) best 0.538, any-part-right 0.670; adult dev
  0.866 vs 0.947; digits 0.986 vs 0.993.
- **K121, null by rules fixed before the runs:** a vote of parts does not reach that ceiling. complement (run
  46816705842) and complement_samme (run 46816708934, attempt 2): adult -0.0064 ± 0.0024, text dev -0.0288 ± 0.0041,
  text held-out -0.0494 ± 0.0046. complement's first weight was wrong for many-class tasks (negative under 0.5
  accuracy); kept on the record as run, fixed in a second file with its own rule, not edited after the result.
- README: proposer numbers re-read (2,939 proposals, 1,703 valid, 484 above label-linear; were Nov 23's 1,097/644),
  store row, Progress row, Next step 5.

## Found
- **Workers idle since 02:31Z** (no pilot commit for 3 h while worker runs succeeded): every open item (87 of 87)
  lacks job inputs (targets/research/code), so ready() offers nothing and each worker run idles ~10 min. Not a crash;
  already measured in P38 today. Lever (P38): attach inputs, experiment items first. This chat's K121 shipped as a
  runnable experiment for that reason.
- **experiment.yml record job has no push retry:** two record jobs finishing together lost a router-runs race
  (run 46816708934 attempt 1); a re-run fixed it. Guard path (workflow): for the owner or a P20e/Q66-style item.
- **WebFetch summaries miscounted** the Hugging Face list (51 vs the raw 47 tasks / 52 tags): counts come from raw
  fetches by script.

## Owner-only
- Merge PR #309: it edits .github/workflows/tests.yml (adds store/test_store.py and experiments/test_complement.py to
  the unit job). Everything else in it is ordinary code.

## Filed (queue, each with touches and origin)
- K122 (follow-up, B9, blocked by K121 → now unblocked): route each input to one part, one runner candidate.
- K123 (follow-up of P3, B1): first proof task, miniF2F's Metamath statements; Metamath chosen over Lean by data
  (Mathlib cache 2.7-5.1 GB, about 4 GB of GitHub's 10 GB cache quota in one project).
- K124 (origin new, B1): framework lane probe (scikit-learn inside the jail unchanged). Sent to review.yml blind
  (prompt router/review/2026-12-02-library-new-items.md on the PR branch); its call is recorded below.
- K125 (follow-up, B3): keep per-item outputs for scored proposals (1,703 lack them).
- P11 next: updated with the above.

## Open, in order
1. Owner: merge #309 (workflow line).
2. K122 (Claude lane: candidate design; rule in experiments/route_select.py before any run).
3. K123, then K125; K124 per the blind review.
4. Library breadth: seeds for parts and methods from an outside machine-readable source (none chosen yet; the
   research lane can find one). Not filed: AGENTS.md admits new directions only while result closures hold.

## Spend
No paid API calls. Claude subscription only. Free compute: GitHub Actions (tests, 2 experiment runs, 1 review run).

## Blind review of the new direction (AGENTS.md step 3)
review.yml run 46817299359, prompt router/review/2026-12-02-library-new-items.md (PR branch), idea-blind.
gpt-oss-120b (Groq): DEFER K124. Rejected in part: its reason cites refusals the test "already shows", but no test
has run (unsupported). Accepted: the cheaper test (import and one fit inside the jail) answers the same first
question; K124 narrowed to it. Nemotron 3 Ultra (NVIDIA): 503 overloaded, no call.

## Continued (same chat, later)
- PR #309 merged by the owner (store in CI).
- **K124 holds** (experiment.yml run 46825117754): scikit-learn 1.9.1 imports, fits and predicts inside the jail
  unchanged, in confine mode: 0.91 s, 132 MB, adult dev 0.834 on 1,000 rows (label-gbdt all train 0.866). A no-cost dry
  run first caught a harness bug (confine maps only command arguments). PR #312 merged after `unit` passed. K124 done;
  follow-up K126 filed (bubblewrap mode; a framework candidate form in the contract).
- **K125 built, PR #311 (needs the owner: propose.yml):** per-item scores and outputs kept beside each proposal's
  result.json, packed (adult 9,989 bytes, text 7,415, lossless); the store ingests them.
- **K123 data:** verifier speeds on set.mm (metamath-knife about 0.6 s, metamath.exe 3.3 s, checkmm 5-6 s, Python
  about 15 s); miniF2F's Metamath statements are commented out and unchecked upstream; the two upstreams differ on 31 of
  488. Stopped: installing metamath-knife in this workspace was refused by the permission check; owner decides.

## Open, in order (updated)
1. Owner: merge #311 (workflow lines); decide whether metamath-knife may be installed (here or in an experiment on CI)
   for K123's statement check.
2. K122 (router per input), K126 (framework lane), K123 once the verifier question is settled.

## Continued again (owner: "follow the data" on the verifier; asked about a Lean arm and shared a Gemini comparison)
- Verifier decision by data: the chat workspace's permission check refused the install, so metamath-knife v0.3.9 is
  built inside the CI experiment (the Forge's measurement compute: free, no secrets).
- **K123 step 1 holds** (run 46827575580; controls passed): 486 of 488 openai/miniF2F statements well-formed against
  set.mm 58e397f (facebookresearch 484); openai 4e433ff pinned. Step 2 (task card, check.py with metamath-knife -v)
  spelled out in the item.
- **K122 step 1 null, forecast before the run** (run 46827726704): selecting the locally most accurate part loses on
  adult, text and digits. With K121: the any-part-right gap is not reachable by vote or input selection. K122 done.
- PR #313 merged after `unit` passed (both experiments, tests, README rows). #311 merged by the owner.
- **K127 filed and widened:** proof arms, one system at a time, on the systems that share miniF2F (Lean 4, Isabelle,
  HOL Light; Metamath done); Gemini's comparison recorded as hypotheses h1-h4. Blind review run 46829107775: DEFER
  (gpt-oss; its "setup first" staging accepted) and KEEP (Nemotron; its local test rejected). Rule staged.

## Open, in order (updated)
1. K123 step 2: the Metamath proof task (card, build, check.py), contract test that run.py does not change.
2. K127 stage A (Lean first): setup cost on CI.
3. K126 (framework lane: bubblewrap; candidate form).

## Continued (third round)
- **K123 step 2 holds** (run 46830660346, PR #314 merged after `unit` passed): `tasks/minif2f`, the first proof task.
  Controls right ('?', '$' injection, 45 cut proofs all 0); runner/run.py unedited ran it with the floor (0.000) in
  146 s; checker 0.36 s/item. CONTRACT.md's untested kinds now include one tested: proofs. K123 done.
- **Drift, inconclusive by its rule** (run 46831996877): the 45 shipped proofs verify 23 on set.mm 2021-07, 21 on 2021-10
  and 2022-06, 4 today: set.mm's changes broke at least 19; 22 are unexplained. For the library: a proof is a result
  only together with the pinned library it was checked against.
- CI caught a test clash (facts/check.py is also 'check'); fixed by loading tasks/minif2f modules by path.
- K128 filed (follow-up): a train split from set.mm's proved theorems; minif2f in runner.yml later (owner merge).

## Open, in order (updated)
1. K128 (minif2f train split), then a first prover candidate above the floor.
2. K127 stage A (Lean setup cost on CI).
3. K126 (framework lane: bubblewrap; candidate form).

## Continued (fourth round)
- **K128 holds** (run 46836183474, PR #317 merged after `unit` passed): minif2f's train split is set.mm's 48,492 proved
  theorems in the task's form; 4 with a miniF2F conclusion left out (leakage guard); 200 of 200 random items verify;
  runner/run.py unedited ran with it (262.5 s, floor 0). K128 done.
- K135 filed: a first prover candidate above the floor (prior art first; one-step closure, then bounded search, then a
  learned ranking), then minif2f in runner.yml (owner merge). (An earlier push of this note named it K129 before the
  item existed: K129 was already taken by the splitter's cut of K128's work, now closed as superseded.)
- K125 closed: live check passed (8 proposals carry peritem.json; the store ingests them, 352,205 -> 386,612 item rows).
- The splitter is cutting this chat's items into worker pieces (K129-K134): the free workers have claimable work again.
- Process note: `git pull --rebase` on the shallow pilot worktree replayed already-landed commits; sync by fetch and
  reset to the remote instead (nothing unpushed is lost that way).

## Open, in order (updated)
1. K135 (first prover above the floor).
2. K127 stage A (Lean setup cost on CI).
3. K126 (framework lane: bubblewrap; candidate form).

## Continued (fifth round)
- Prior art read for K135 (arXiv 2109.00110): miniF2F Metamath GPT-f Pass@1 1.0% valid; Lean GPT-f 23.9%, Lean's
  deterministic tidy 16.8%. Proving is where Lean is cheap; Metamath is the cheap exact checker. K135 set to medium and
  after the Lean task.
- **Lean arm** (Claude tier review of the worker's PR #315, landed as #323 after `unit` passed on the head): first rule
  fails on a cache gate that did not fit (run 46842524263: 1.65 min, 9.5 GiB vs 5 GiB for Actions-cache storage the arm
  does not need); second rule, fitted and fixed before its run, holds (run 46843018314): cold setup 1.73 min, 500 of 500
  statements elaborate at 0.04 s each. K131 confirmed, K132 done, K133 superseded.
- CI does not run on bot-token PRs (#315), and a README-only push started no run on #323; `tests.yml` dispatched on the
  branch gave the head its `unit` check before the merge.

## Open, in order (updated)
1. K127 next: a Lean proof task beside tasks/minif2f (checker = elaboration with no sorry, no new axioms).
2. K135 (Metamath prover; expect about 0-2% from prior art).
3. K126 (framework lane: bubblewrap; candidate form).


## Round 6 (2026-12-03)
- **P34 merged** (PR #337, squash 35aec91c; branch kept because PLANs cite its commits): Lean 4 task `tasks/minif2f_lean`; lean-tactics proves 60 of 256 dev (0.234 +- 0.027; originals 58/244) under the hardened checker, run 47000293909 holds. README row added.
- **Checker attacked before model proofs count.** spoof4 (run 47004883958, PR #339): held by the rule's letter but its spoofs never elaborated -- a test that tested nothing; lesson: every attack test needs a control that the attack ran. spoof5 (run 47005412309, PR #340): invalid by its own rule (marker matched as raw stdout, but Lean captures a tactic's IO.println into a message). Data: run_tac IO runs during elaboration; exit 0 before the print leaves no message (scores 0). fd-1 write not tested.
- **Decision by prior art:** sandboxed olean compile + SafeVerify replay/statement match in a separate process (arXiv 2608.11941; SafeVerify). Filed K147 (follow-up, B1); P34 now blocked by K147.
- **Free provers (data):** Leanstral 1.5 is free on Mistral's API (deprecated 2026-09-29) but the Forge has no MISTRAL_API_KEY (router log: secret not set, 32/32) -- owner-only credential, optional. Alternatives on keys we hold: NVIDIA NIM / Groq general models; CPU-run 8B provers (Goedel-Prover-V2-8B, Kimina-Prover-Distill-8B; no HF serverless providers).
- Open line, in order: K147 -> free-model prover candidate on dev (P34 keep rule) -> minif2f_lean in runner.yml; K135; K126; K127 next arms.
- Spend: free CI only; no paid calls.
