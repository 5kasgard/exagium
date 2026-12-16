# Forge periphery map: 5kasgard/exagium outside the core loop

Snapshot: main `a9c55a5b2` (2026-12-16T17:32Z). Pilot branch `pilot/lgn-20261115` head 2026-12-16T18:51Z. API time about 2026-12-16T19:30Z.
"14 d" means runs created on or after 2026-12-03. Run counts come from `gh api .../actions/workflows/<id>/runs`, and the raw table is `/home/claude/map/wfruns.tsv`.
Cloudflare figures come from read-only GET and GraphQL queries plus one D1 `SELECT`. Nothing was written or dispatched. Axiom (`axiom-v7`) was not touched.

Caveats:
- **The local clone was shallow (14 commits) until I unshallowed it.** On a shallow clone, commit `d36b5e1` (#544) looks like a root commit that adds 1,033 files and every directory looks "last touched 2026-12-16". Any agent that reads history from a shallow clone gets that wrong.
- `git ls-remote` shows 396 branches.
- Every PR is merged under the single account `5kasgard` (merged_by = 5kasgard for #544–#553). So owner merges cannot be told apart from agent merges through the API. Only PR bodies, trailers and handoff notes say who acted.

---

## 1. Top-level directories

- LIVE: a workflow that ran in the last 14 days executes this code, directly or as an imported library.
- LIB-LIVE: there is no workflow of its own, but live code imports or reads it.
- TEST-ONLY: only `tests.yml` touches it.
- DORMANT: nothing live runs it.

| dir | what it is | files / lines | last real commit | status | evidence |
|---|---|---|---|---|---|
| agent/ | opencode harness config (`oc_pick.py`, `models.json`, `run.sh`) for issue-comment agent runs | 9 / 511 | 2026-11-25 | DORMANT | Only `opencode.yml` runs it: 9 runs in 14 d, all `skipped`, last 2026-12-11. Also on `act-deploy`/`agent-deploy` (0 runs in 14 d). |
| audit/ | Periodic indicators (`audit/periodic/indicators.py`), reviews and fabric docs. The queue and notes live on the pilot branch. | 34 / 2,863 | 2026-12-16 | LIVE | whole-audit.yml (schedule, last 2026-12-15, issue #534), dash-snapshot.yml, worker.yml |
| authors/ | Model and agent authorship cards (12) and session logs (13) | 26 / 888 | 2026-12-16 | LIB-LIVE | Ingested by `store/build.py`. Validated by `store/test_store.py` in tests.yml. No workflow writes it; only Antigravity sessions plus one Claude shift (12-08) wrote logs. |
| compose/ | P12 zero-token C cascades (optdigits, adult) | 8 / 1,038 | 2026-12-15 | LIB-LIVE | `experiments/compose_cascade.py` (experiment.yml run 49293364777, 12-14); `runner/proposals/propose.py` reads its lineage; `worker/shift_brief.py`. No scheduled use. |
| counter/ | Cachegrind instruction/cache counter | 15 / 1,310 | 2026-11-23 | LIB-LIVE | counter.yml has 0 runs since 11-24. `counter/count.py` is called by `runner/run.py` (used by propose.yml and experiment.yml) and by `experiments/distill_text.py`. |
| distill/ | P19 zero-token C distillation (optdigits, text) | 7 / 1,425 | 2026-12-15 | LIB-LIVE | `experiments/distill_*.py` (runs 49276723485, 49436586627); propose.py lineage; shift_brief |
| experiments/ | Pre-registered experiment modules (49 py) | 52 / 8,732 | 2026-12-17 | LIVE | experiment.yml: 30 runs in 14 d (dispatched by `worker/dispatch_experiments.py`) |
| fabric/ | Cloudflare/Vercel services plus `dash/`, `discord/`, `sandbox/`, `workbench/` | 56 / 11,061 | 2026-12-16 (dash only); deployable code last changed 11-25 to 12-09 | LIVE (dash, discord, workbench, sandbox) / deploys DORMANT | dash-snapshot 330, schedules 332, notify 1,350, sandbox-eval 111, models-rank 14 runs in 14 d. See §2. |
| facts/ | Registered external facts (`register.json`) and checker | 4 / 997 | 2026-12-12 | LIVE | worker.yml idle job runs `facts/check.py` and pushes `facts/status.json` to worker-runs (worker.yml:456) |
| investigations/ | One folder, `inference-economics-2026-11` | 3 / 318 | 2026-12-08 | TEST-ONLY | tests.yml:75. Its PR #259 branch is still open. |
| kaggle/ | GPU lane: Kaggle T4 x2 kernels | 8 / 861 | 2026-12-09 | DORMANT since 12-09 | kaggle.yml: 10 runs, last 2026-12-09 (48284906811) |
| ledger/ | Append-only ledger: 10 entries plus anchors (on main). Budgets and calls live on worker-runs. | 26 / 92 | 2026-12-04 | LIVE (checked), no new entries | record.yml runs daily (18 in 14 d, all success), but its last entry is 10 (2026-12-03, run 47100188052). `worker/ledger.py` writes worker-runs `ledger/`. |
| loop/ | Original jailed train/score loop, `confine.c`, `timer.c`, seccomp filter, `scale.py` | 55 / 17,698 | 2026-11-26 | LIB-LIVE (jail only) | loop.yml has 0 runs since 11-26 (push on `loop/**` only). `runner/jail.py:20-21` imports `loop` as a library. The rest (`results/`, `candidates/`, `baselines/`, `scale.py`) is not run. |
| modal_lane/ | Modal lane (only a `hello` job) | 2 / 53 | 2026-12-09 | DORMANT since 12-09 | modal.yml: 3 runs, all on 12-09. Only output: `modal/hello/48263408937/result.json` (python version, 17 CPUs). |
| probe/ | Machine probe (cache levels, bandwidth) | 7 / 5,890 | 2026-11-26 | DORMANT (+tests) | No workflow. Only referenced as a directory name in indicators, repo_index and packaging_count. |
| record/ | Ledger writer, Sigstore/OTS anchoring | 32 / 3,667 | 2026-11-26 | LIVE | record.yml (`record/record.py check-anchors`, daily). Its cron `17 3 * * *` fires between 04:29Z and 23:22Z, up to 20 h late. |
| research/ | Literature cards (86 md) written by the free worker | 86 / 1,896 | 2026-12-16 | LIVE (output) | worker.yml research job (e.g. PR #563 R163) |
| router/ | Model pools, `slots.py`, `selector.py`, benches, keys probe | 168 / 40,328 | 2026-12-16 | LIVE | Imported by worker/tier/split/code_job. router.yml: 4 runs in 14 d, last 12-10. |
| runner/ | Task-contract runner, jail, proposer, results (mostly JSON/TXT result data) | 226 / 1,316,451 | 2026-12-16 | LIVE | propose.yml (866 runs in 14 d), experiment.yml, tier/worker imports. runner.yml itself has been dormant since 11-19. |
| runs/ | 4 JSON evidence files from 2026-11-05 and 11-10 (count runs, probe C) | 4 / 4,629 | 2026-11-05 | DORMANT (evidence) | Cited by `record/experiments/anchors/*` and `counter/README.md`. Nothing reads it. |
| store/ | SQLite knowledge store builder and query (P11) | 9 / 2,387 | 2026-12-16 | LIB-LIVE | `experiments/system_spine_audit.py` and others, `runner/proposals/propose.py`, `worker/shift_brief.py`, `worker/provenance.py` |
| tasks/ | Task cards and builders (adult, text, optdigits, sat, drift, anomaly, minif2f, minif2f_lean) | 18 / 1,848 | 2026-12-10 | LIVE | Every runner and experiment run |
| tests/ | Workflow tests, zizmor baseline, canary briefs | 7 / 534 | 2026-12-12 | LIVE | tests.yml (416 runs in 14 d) |
| transfer/ | Nov-18 transfer study (families x tasks) | 28 / 4,733 | 2026-11-20 | DORMANT (+tests) | transfer.yml: last run 2026-11-18. Listed only as a "code dir" in `worker/split.py:30` and `repo_index.py`. |
| verifications/ | Nov 6 and Nov 12 independent verification bundles | 29 / 29,510 | 2026-11-12 | DORMANT | No references except `audit/periodic/2026-11-18-baseline.json` and the indicators path list |
| worker/ | The queue worker, tier, split, generator, spine, ledger, etc. | 55 / 12,419 | 2026-12-17 | LIVE | worker.yml (1,868 runs in 14 d), tier.yml (138), etc. Core loop, out of my scope. |

**Dormant mass:**
- 8 directories (agent, investigations, kaggle, modal_lane, probe, runs, transfer, verifications): 116 files, about 46,500 lines.
- loop/: about 17,700 lines, of which only `loop.py`, `confine.c` and the seccomp header are reached, through `runner/jail.py`.
- runner/: 1.3 M lines of committed result data.

**Scope lists in code:**
- `worker/split.py:30` names worker, router, runner, tasks, store, facts, transfer and experiments as the dirs the splitter may target. That includes dormant transfer/ and leaves out compose/ and distill/, the two dirs with the newest product results.
- `worker/repo_index.py:12` lists loop, probe, counter, transfer, record and audit but not compose, distill or fabric.

---

## 2. Deployed services

The Cloudflare account has 6 `forge-*` Workers plus 3 non-Forge scripts. Deploy times are each script's `modified_on`. Requests are 2026-12-03 to 12-16 from Workers analytics.

| workflow | deploys | where | last deploy (CF modified_on / run) | code changed after deploy? | requests 14 d | live loop depends on it? |
|---|---|---|---|---|---|---|
| act-deploy | `forge-act` (`fabric/act/worker.js`): write MCP (bearer token), Discord interactions, **Cloudflare cron clock**, D1 `forge-record` | act.exagium.xyz | 2026-11-26T20:41Z / run 45892841537 | No (`fabric/act` last commit 2026-11-26T20:40Z) | 1,667 | **YES.** Its crons dispatch `schedules.yml` (:05 hourly, which runs the worker watchdog that restarts worker.yml if it has not run for 30 min), `dash-snapshot.yml` (:41), `sandbox-eval.yml` (every 3 h) and `models-rank.yml` (19:13 daily). `CRON_JOBS` is in `fabric/act/wrangler.toml:33`. |
| agent-deploy | `forge-agent` (`fabric/agent/worker.js`): server-side agent loop behind Discord, Durable Objects Chat and Gateway | no public route (service binding from act) | 2026-11-26T20:55Z / 45894478002 | No | 1,967 (about 143/day, flat) | No. The flat rate fits the Gateway Durable Object's Discord heartbeat alarm. The D1 activity log's last agent/Discord/act event is **2026-11-28T20:48Z**, so nothing has used it for about 18 days. |
| box-deploy | `forge-box`: E2B persistent sandboxes as MCP tools | box.exagium.xyz | 2026-11-26T19:20Z / 45882883740 | No | 1,079 (caller UNMEASURED) | No. Referenced only by forge-agent's tool config and forge-chat's health list. |
| cfbox-deploy | `forge-cfbox`: Cloudflare Containers eval box (Durable Object `EvalBox`) | cfbox.exagium.xyz | 2026-11-26T03:22Z / 45748400198 | No | 441 | No. The eval ended on 11-27 (`fabric-data:sandbox/cf-eval.json`, last cycle 2026-11-27T09:17Z). |
| chat-deploy | `forge-chat`: the owner's own chat and `/dash` page (reads `fabric-data/dash.json`), behind Cloudflare Access | chat.exagium.xyz | 2026-11-25T21:34Z / 45705474189 | No | **9 (all on 2026-12-06)** | No. Effectively unused. dash-snapshot still builds `dash.json` for it 24 times a day. |
| connector-deploy | `forge-connector` (`fabric/worker/worker.js`) = **the "Exagium" MCP connector** | connector.exagium.xyz/mcp | 2026-12-09T10:49Z / 48285000744 | No (`fabric/worker/worker.js` last commit 2026-12-09T10:48Z) | 1,526 (41–218/day; about 24/day are dash-snapshot's health probe) | Read-only, outside the loop. The owner and chats use it. |
| workbench-deploy | LobeHub v2.3.6 workbench on **Vercel Hobby** + Neon Postgres + R2 (not Cloudflare Workers) | workbench.exagium.xyz | run 45599023282, 2026-11-25 | `fabric/workbench` last changed 11-27 (workbench-manage syncs config; last run 11-26) | UNMEASURED (Vercel) | Yes, weakly. `schedules.yml` logs into it with `@lobehub/cli` and runs the daily `morning-brief` agent (`fabric/workbench/config/schedules.json`). Last status: 2026-12-15T20:05Z, exit 0, 110 s (`fabric-data:schedules/status.json`). |

**The Exagium MCP connector** (`fabric/workbench/...` is not involved):
- Code: `fabric/worker/worker.js` (159 lines), deployed as `forge-connector` by connector-deploy.yml from `fabric/worker/wrangler.toml`. It has no secrets.
- Tools: queue_summary, queue_item, queue_search, recent_events, findings, read_note, latest_results, read_result.
- Data, all read as unauthenticated public raw files with a 60 s Cloudflare cache:
  - `audit/2026-11-17/queue.json` and `QUEUE.md` on **`pilot/lgn-20261115`**.
  - `audit/notes/`, `audit/fabric/`, `audit/spine/` and `audit/findings/` on that branch.
  - Commit messages (GitHub REST `commits?sha=router-runs`) plus files under `experiments/`, `kaggle/`, `modal/` and `router/` on **`router-runs`**.
- It does not read `main`, `worker-runs` or the store.
- The 12-16 chat handoff notes that `queue_summary` shows raw "done" (485), including 131 items closed by the drain script.
- Note: `queue_summary` still carries the static note "Items a free worker can claim need a job type... see P38" (worker.js:59).

**Unused write and sandbox surface:**
- The D1 `forge-record.events` table records the last write-path activity: act/agent/Discord on 2026-11-26 to 11-28 (Bateman 81 events, gpt-oss-120b via forge-agent 4, LobeHub models 8), then nothing.
- forge-act's write MCP and the Discord agent loop have had no recorded use for 18 days. They stay deployed and hold GH_TOKEN, ACT_TOKEN and Discord secrets.

---

## 3. External compute lanes

| lane | what exists | last real use | measured output |
|---|---|---|---|
| Kaggle (GPU) | `kaggle/lane.py`, jobs `hello`, `prover_timing`, `prover_batch`; kaggle.yml; secrets KAGGLE_USERNAME/KAGGLE_API_KEY | 2026-12-09 (run 48284906811) | 10 runs, all on 12-08 and 12-09. Goedel-Prover-V2-8B on T4 x2: transformers 6.0–6.8 tok/s, about 85 min per attempt, fails P34's 6-min rule (run 48214872850). vLLM batch of 32 at 8,192 max tokens: load 211 s, batch wall 1,634 s, 4+ requests hit the length cap (`router-runs:kaggle/prover_batch/48284906811/timing.json`). The one complete proof was rejected by the K147 checker (experiment 48240895755, fails). `minif2f_lean_goedel2_shim` fails (48284849627). **Nothing since 12-09.** |
| Modal | `modal_lane/jobs/hello.py`, modal.yml | 2026-12-09 (48263408937) | `hello` only: Python 3.12.16, gVisor, 17 CPUs, 5 s wall. No real job was ever run. |
| Cloudflare Containers | `fabric/cfbox` + `fabric/sandbox/cf_eval.py` | eval cycles 2026-11-26 to 11-27 | 1 vCPU, 414 MB, bwrap OK, landlock unavailable, create 3.6 s, snapshot resume 0.12 s. Last cycle `ok:false` (process not alive after resume). **sandbox-eval.yml still runs every 3 h (111 runs in 14 d) and prints only "cloudflare: already ended"** (run 49869872037): zero output per run. |
| E2B | `fabric/box` + `fabric/sandbox/e2b_eval.py`, `e2b_sizes.py`; box-sizes.yml | 2026-11-27 (killed 09:17Z) | Templates s/m/l/xl (2–8 GB, 1–8 CPU) built 11-26. Pause/resume 0.2/0.35 s over 10 cycles. Not used by the loop since. |
| Cloudflare Workers AI | `router/slots.py` reader `@cf/openai/gpt-oss-120b`, drafter/code_reviewer fallback | 2026-12-16T18:31Z | 96 calls in 14 d, 96 ok (worker-runs `ledger/calls.jsonl`) |
| Hugging Face | Mentioned in `fabric/dash/models.py` and `router/keys_probe.py`; `store/` ingests 52 HF pipeline tags. kaggle/README rules out ZeroGPU (5 GPU-min/day). | No compute use found | UNMEASURED / none. No HF inference or Spaces lane exists in code. |
| GPU generally | Kaggle T4 only | 2026-12-09 | As above. No Lambda or other GPU lane in the repo. |

**Model-call mix, 14 d** (worker-runs `ledger/calls.jsonl`, 12,676 rows, through 2026-12-16T18:50Z; 5,241 calls since 12-03):

| pool | calls | ok |
|---|---|---|
| nvidia | 2,974 | 2,541 |
| **anthropic** (claude-haiku-5-5) | **885** | 873 |
| openrouter | 675 | 642 |
| openrouter_paid | 310 | 163 |
| groq | 301 | 296 |
| cloudflare | 96 | 96 |

- Since 12-12, openrouter_paid has made 120 calls with 0 ok.
- 24 more 403s were logged after the circuit breaker (#548) merged at 09:45Z on 12-16.
- The anthropic calls before 12-16 (766) carry no slot. The pilot branch has 78 commits since 12-10 by `tier-claude-haiku-5-5`, so the tier runs on paid Haiku.

---

## 4. Workflows with 0 runs in 14 days (33)

| workflow | state / last run | verdict | one line |
|---|---|---|---|
| act-deploy | 11-26 | **manual tool, in use** | Redeploys forge-act, which is the live cron clock. Keep. |
| agent-deploy | 11-26 | abandoned | forge-agent's Discord loop has had no D1 events since 11-28. |
| anchor-test | disabled_manually, 11-05 | superseded | Anchor experiment done. record.yml does the anchoring. |
| app-probe | 12-01 (PR) | superseded | One-off proof that the worker App can mint tokens. The App now commits as `exagium-worker-5kasgard[bot]`. |
| bench | disabled, 11-11 | abandoned (complete) | bench-1 (OpenHands CLI). |
| bench2 | disabled, 11-11 | abandoned (complete) | bench-2 done ("benches 2–5 complete", README). |
| bench3 | 11-17 | abandoned (complete) | bench-3 batches finished. |
| bench4 | 11-17 | abandoned (complete) | Harness comparison done. |
| bench5 | 11-17 | abandoned (complete) | NIM pool bench done. |
| bench6 | 11-19 | superseded | P28 illusion probe done. bench6-env carries P28 (last 12-05). |
| box-deploy | 11-26 | abandoned | E2B box not used since 11-27. Still allow-listed in forge-act `ALLOW_WORKFLOWS`. |
| box-sizes | 11-26 | abandoned | Template sizing done. Allow-listed in forge-act. |
| cfbox-deploy | 11-26 | abandoned | Container eval ended 11-27. Allow-listed in forge-act. |
| chat-deploy | 11-25 | abandoned | forge-chat: 9 requests in 14 d. |
| claude-key | 11-20 | superseded | One-off key-shape check. keys-probe.yml covers keys. 0 references. |
| confirm | 12-02 | manual tool (finished use) | P5b/P5c held-out confirm. On the owner-only guard list. README cites its runs. |
| counter | push on `counter/**`, 11-24 | manual or auto tool, idle by design | Fires only when counter/ changes; counter/ unchanged since 11-23. |
| gate | 12-03 | **manual tool, referenced** | Test-gated scoring for ledger-frozen plans (P5d, K144). In README and AGENTS process. |
| keeper | 11-19 | wired fallback, unexercised | propose.yml:63 hands over to keeper.yml when the budget is spent. Not triggered since 11-19 (forge-act cron took over clocks, PR #218). |
| loop | push on `loop/**`, 11-26 | idle by design / superseded for scoring | runner.yml and experiment.yml score now. loop/ unchanged since 11-26. |
| make-work | 11-20 | superseded | The worker idle job does the splitting (`worker/backlog.py:11`). |
| or-key | 11-20 | superseded | One-off OpenRouter account check. 0 references. |
| pick-arm | 11-20 (failure) | abandoned | Research source-pick A/B finished. |
| probe-youtube | 11-19 | abandoned | One-off YouTube key check. 0 references. |
| reader-bake | 11-20 | abandoned (complete) | Fallback readers baked once (`router/slots.py:7` cites run 44720253829). |
| record-e2e | 11-05 | superseded | Copy of the record writer on branch `e2e-main`. record.yml is the writer (its header still says "The ledger's only writer"). |
| rerank-arm | 11-20 | abandoned (complete) | P32 rerank test. |
| runner | 11-19 | manual tool, superseded in practice | General runner. experiment.yml calls `runner/run.py` directly now. |
| search-probe | 11-19 | abandoned | One-off source health check. 0 references. |
| transfer | 11-18 | abandoned (complete) | Transfer step 1 done Nov 18. |
| workbench-deploy | 11-25 | manual tool for a live service | Workbench serves the morning brief. |
| workbench-logs | 11-25 | manual tool | Allow-listed in forge-act. |
| workbench-manage | 11-26 | manual tool | Syncs workbench config. Allow-listed in forge-act. |

Two workflows also exist only in the API, with no file: `record-q2` (disabled) and `dependabot/update-graph`.

**Live workflows burning runs for little or no output:**
- sandbox-eval: 111 runs in 14 d, all no-ops.
- dash-snapshot: 330 runs in 14 d, feeding `dash.json` to forge-chat, which received 9 requests.
- notify: 1,350 runs in 14 d, workflow_run, last one skipped.

---

## 5. Docs vs reality

Legend: TRUE = matches code and run record. FALSE = contradicted. STALE = was true, now superseded. UNVERIFIED = not re-derived here (cost), source named.

### README.md
| # | claim | verdict | evidence |
|---|---|---|---|
| R1 | "Plans and verdicts are recorded in an append-only ledger anchored outside the repo... Other results... not in the ledger yet" | TRUE (and the ledger is idle) | 10 entries. Last entry 2026-12-03 (run 47100188052), OTS upgrade 12-04. record.yml runs daily but adds nothing. None of the Dec 6–16 results are in it. |
| R2 | "Where it is now": PR #544 "open... awaiting owner merge... not yet active in live CI" | **FALSE (stale)** | #544 merged 2026-12-16T06:26Z (`d36b5e1`), the same day. README was not updated by #546 or #547. |
| R3 | Three live experiment.yml audits on main "hold" (runs 49716668553, 49716676666, 49716686039) | TRUE | All success on main 12-16T04:15Z. router-runs commit messages say "holds". |
| R4 | P19/P12 runs 49276723485, 49293364777, 49436586627 | TRUE | All success. distill_text verdict "fails" is recorded as such. |
| R5 | "Everything runs on free compute: GitHub Actions... plus free model tiers" | **FALSE** | 885 Anthropic Haiku calls and 310 paid-OpenRouter calls in 14 d (`calls.jsonl`). Tier commits by `tier-claude-haiku-5-5`. Cloudflare Workers Paid (cfbox). PR #547 makes Haiku the first coder. |
| R6 | How it works step 2: "`loop/` retrains it in a jail... scores it on dev" | STALE | loop.yml has not run since 11-26. Scoring is runner/ + propose/experiment. loop/ is only the jail library (`runner/jail.py:21`). |
| R7 | "loop 23 of 24 runs ok; counter 21 of 21" | STALE | loop now 31 success / 3 failure of 34. counter 25/25. Both dormant. |
| R8 | Who does what, Agent coding: "coder chain in router/slots.py (paid DeepSeek V4.1 Flash first, Nemotron 3 Ultra free)" | **STALE** | `router/slots.py:44` puts `("anthropic","claude-haiku-5-5")` first since #547 (12-16T07:50Z). Paid DeepSeek has been 403 since 12-12. |
| R9 | Agent coding row: verified 71 of 591 code runs; 34/258 then 1/59 after credit ran out | UNVERIFIED | Source is `audit/notes/2026-12-16/paid-outage-code-pass.md` (pilot), not re-derived. |
| R10 | "High-volume bursts: Cerebras, xAI... 50 and 30 calls a day" | TRUE (caps) | `router/engines.py:89-90` |
| R11 | "The Claude session drains its review and escalation tiers twice a day" | **STALE** | Shift handoffs: twice daily to 12-10 (0840Z/2240Z), then once at 1720Z on 12-11, 12-15 and 12-16. None on 12-12 to 12-14. The cut to nightly was an owner decision on 12-11. |
| R12 | "required pools probed daily" (router status) | **FALSE** | router.yml last ran 2026-12-10T19:16Z, keys-probe.yml 12-10. No daily schedule found. models-rank runs daily via forge-act cron but ranks models; it does not probe pools. |
| R13 | `runner/proposals/` "running 24/7" | STALE (stopped) | propose.yml last run 2026-12-16T01:11Z (49690490933): "SWITCH: not chaining". The 12-16 shift note confirms it waits on K260. |
| R14 | `worker/` "running 24/7" | TRUE | worker.yml 1,868 runs in 14 d, latest 2026-12-16T19:22Z. schedules.yml watchdog restarts it. |
| R15 | Nov 26 row: "four Cloudflare cron triggers in forge-act now dispatch them" | TRUE | `fabric/act/wrangler.toml` crons. schedules/dash-snapshot/sandbox-eval runs are all `workflow_dispatch`. |
| R16 | "Open work is in one queue: `audit/2026-11-17/QUEUE.md` on the pilot branch" | TRUE | 683 KB QUEUE.md; queue.json 2.35 MB |
| R17 | "the four workflow-file findings... wait for the owner (403)" | UNVERIFIED / likely STALE | Workflows are now edited via owner-merged PRs (#491, #547 touched worker.yml). F006/F033/F011/F009 status not checked in `audit/findings/`. |
| R18 | Status: `store/` "...research_cards (85)..." / `research/` | TRUE-ish | research/cards has 86 md files now (R163 added 12-16). |
| R19 | Next 5: "testing `compose/` text cascades + `label-kn-lut` on `runner.yml`" | open intent; runner.yml has not run since 11-19 | — |
| R20 | Nov 19 row: "the weekly indicators now run on CI and report to the owner as an issue" | TRUE now, but history gone | whole-audit runs weekly (12-01, 12-08, 12-15). **Only one issue exists in the repo (#534, 12-15).** The issue #1 the README cites and the 11-24/12-01/12-08 audit issues are not returned by `issues?state=all`. |

### AGENTS.md
| # | claim | verdict | evidence |
|---|---|---|---|
| A1 | `python3 -I worker/shift_brief.py` is under 2 KB | TRUE | 869 B on a main checkout. Locally it printed "(queue unavailable...)" because the queue lives on the pilot branch. |
| A2 | `queue.json` is 1.68 MB, `QUEUE.md` 0.50 MB (2026-12-08) | STALE (dated) | Now 2.35 MB and 0.68 MB |
| A3 | Owner-only path set in `worker/workflow_guard.py`, checked by `worker/test_workflow_guard.py` | TRUE | tests.yml:57 runs it |
| A4 | "As of 2026-12-10 every workflow holds a secret or scores results" | UNVERIFIED (test not re-run) | Consistent with workflow_guard. Note `schedules.yml` holds LOBEHUB/DISCORD secrets. |
| A5 | `keyed-merge`: approved model-written keyed-code changes go to the owner's daily list | TRUE in code | #496 (12-11). Shift merged held PRs #538/#539 on 12-16 under this lane. |
| A6 | "Close with `worker/closeout.py`" | PARTLY TRUE | The 12-16 shift note was made by closeout.py. The 12-16 chat handoff says it was hand-written because "closeout.py needs a delta with author cards this chat does not have". |
| A7 | experiment items become dispatchable once `experiments/<name>.py` holds its rule; `worker/dispatch_experiments.py` runs them | TRUE | experiment.yml 30 runs in 14 d. K202 shows the path, which failed twice on import and was fixed by #567. |
| A8 | Every session writes a handoff to `audit/notes/<date>/` on the pilot branch | PARTLY TRUE | Shifts and chats do. Antigravity wrote notes for 12-14/15/16. Free workers are not sessions. |
| A9 | `origin: new` items go to `review.yml` for blind review | UNVERIFIED / doubtful | review.yml last ran 2026-12-10T21:10Z (30 runs in 14 d, none after 12-10). The 12-16 chat added K260/K261/P45/R160 as "origin follow-up", so no review was required. |
| A10 | "Never merge a PR whose tests.yml `unit` is red or missing" | PARTLY FALSE in record | 12-16 shift table lists #567 with `unit` run "-" (merged 17:32Z). Its own note says #565 has a red unit (still open, fine). |

### authors/README.md
| # | claim | verdict | evidence |
|---|---|---|---|
| U1 | Validated on every PR by `store/test_store.py` in tests.yml | TRUE | tests.yml:67 |
| U2 | "Every automated change records explicit authorship (authors/log/ and commit trailers)" | **FALSE** | Since 12-10: 68 commits on main, only 15 trailer lines (all Antigravity). 0 author logs since 12-08 for Claude Code, Claude chat or the free worker. 13 logs exist in total: 11 Antigravity/Gemini/orchestrator, 1 Claude shift (12-08). The 8 chat PRs #546–#553 have no trailer. |
| U3 | Antigravity records `antigravity-plan-exec` with `model: null` when unexposed | TRUE | PR bodies #526–#545: "Authored-by-model: antigravity-plan-exec (Antigravity; unexposed-harness)" |

### Newest 3 notes on pilot/lgn-20261115
These are `audit/notes/2026-12-16/HANDOFF-shift-2026-12-16-1720Z.md` (17:33Z), `HANDOFF-chat-wiring-2026-12-16.md` (10:12Z) and `pr488-measure.md` (09:52Z).

| # | note | claim | verdict | evidence |
|---|---|---|---|---|
| N1 | shift 1720Z | propose.yml idle 16 h = SWITCH stop, not a crash (run 49690490933) | TRUE | Last propose run 01:11Z, success |
| N2 | shift | Landed #538 (`c87ea653a`), #539 (`3f5ac5496`), #566 (`0fdfa8eb4`), #567 (`a9c55a5b2`) | TRUE | SHAs on main |
| N3 | shift | "worker.yml 0.4 h, tier.yml 0.2 h since success"; unit green on main | TRUE at time | worker/tier runs through 19:22Z |
| N4 | shift | "$0 paid API calls" | TRUE for the shift itself. Misleading if read as system spend. | The system made 120 Anthropic calls on 12-16 (`calls.jsonl`). |
| N5 | shift | Review-lane PRs #557–#565 are the Haiku tier's; #565 red unit | TRUE (open) | 12 open worker PRs #557–#571 |
| N6 | chat wiring | "#544 was merged by the owner during the review"; "Merged by Claude: #546, #548" | UNVERIFIABLE from API | merged_by = 5kasgard for all (single account) |
| N7 | chat wiring | Owner merged #549–#552 (~10:30Z), #553 open | MINOR INCONSISTENCY | API: #553 merged 2026-12-16T10:21Z, so before the "late update" that lists it as open. Minor inconsistency. |
| N8 | chat wiring | openrouter_paid booked $0.15–0.24/day for 403s on 12-15 | UNVERIFIED | — |
| N9 | chat wiring | Code runs 591, verified 71 (12%); 259 code items, 8 touch product code | UNVERIFIED | Cites provenance.py at b40b3451a |
| N10 | chat wiring | "Scheduled... nightly-shift measurement (2026-12-18)", re-measure on 12-27 (trig_015X1F...) | UNVERIFIED | Claude scheduled tasks, outside the repo |
| N11 | pr488-measure | 105 code drafts, 20 with review_repair, 4 of 20 turned (undecided); 0 drafts over 80 lines reviewed | UNVERIFIED (not re-derived) | Artifacts API. The note says its scripts were not committed, so it cannot be reproduced from the repo. |
| N12 | pr488-measure | "Only later change to worker/code_job.py: #544" | STALE by end of day | #552 (10:06Z) also changed code_job.py |

---

## 6. Who else changes the repo: merged PRs since 2026-12-10 (63)

| prefix | n | actors |
|---|---|---|
| `worker/` | 21 | free worker bot 20; Claude Code 1 (#468) |
| `feat/` | 9 | Antigravity 6 (#522, #524, #526, #528, #530, #532); Claude Code 1 (#466); Claude chat 2 (#550, #553) |
| `fix/` | 8 | Antigravity 2 (#542, #544); Claude chat 6 (#546–#549, #551, #552) |
| `claude/` | 7 | Claude Code chats/shifts (#463, #464, #488, #494, #495, #496, #501) |
| `docs/` | 5 | Antigravity 4 (#527, #529, #531, #545); Claude Code 1 (#457) |
| `shift/` | 4 | Claude nightly shift (#490, #491, #566, #567) |
| `results/` | 2 | Antigravity orchestrator-neon (#523, #525) |
| `graph/` | 2 | Claude Code (#475, #478) |
| `k*` (`k201-scale`, `k226-lateness`) | 2 | Claude Code shift 12-15 (#535, #537) |
| `chore/` | 1 | Antigravity (#533) |
| `tier/`, `closeout-notes-append` | 2 | Claude Code (#467, #536) |

By actor:
- Free worker bot: 20
- Claude Code: 14 non-shift + 6 shift
- Antigravity: 15 (plan-exec 11, orchestrator-neon 4)
- Claude chat: 8, untrailed

Full table:

| PR | merged (UTC) | branch | actor (from PR body) | title |
|---|---|---|---|---|
| #457 | 2026-12-10T11:11 | `docs/readme-dec10` | Claude Code | README: Dec 10 progress row |
| #459 | 2026-12-10T08:46 | `worker/K199-48429888097` | free worker (bot) | worker: K199 (code): pr |
| #463 | 2026-12-10T08:51 | `claude/backlog-long-spec` | Claude Code | backlog: name specs longer than the code reviewer reads (K199 rejected twice for it) |
| #464 | 2026-12-10T09:02 | `claude/k191-batch3` | Claude Code | K191 probe: batch 3 rows (run 48507592945, 95 of 174 with a verdict) |
| #466 | 2026-12-10T11:11 | `feat/workflow-self-merge` | Claude Code | merge guard: one tested owner-only policy; secret-free non-scoring workflows may self-merge (none to |
| #467 | 2026-12-10T18:34 | `tier/source-merge-cap` | Claude Code | tier: cite a source for the 80-line merge cap (unchanged value) |
| #468 | 2026-12-10T18:34 | `worker/split-test-in-files` | Claude Code | split: stop rejecting sub-items that name their own test in files (P38: 2 -> 15 passing on real reje |
| #473 | 2026-12-12T21:31 | `worker/K208-48626249583` | free worker (bot) | worker: K208 (code): pr |
| #474 | 2026-12-11T17:25 | `worker/K210-48627761434` | free worker (bot) | worker: K210 (code): pr |
| #475 | 2026-12-10T20:05 | `graph/query-cli` | Claude Code | worker: graph_q.py — ask the record as a graph in ≤2 KB (P21) |
| #476 | 2026-12-10T20:10 | `worker/R145-48634452474` | free worker (bot) | worker: R145 (research): research/cards/R145.md |
| #477 | 2026-12-10T20:13 | `worker/R146-48635320913` | free worker (bot) | worker: R146 (research): research/cards/R146.md |
| #478 | 2026-12-10T20:15 | `graph/lenses` | Claude Code | graph_q: lineage, informs and owner lenses (P21) |
| #479 | 2026-12-11T17:25 | `worker/K212-48636987755` | free worker (bot) | worker: K212 (code): pr |
| #480 | 2026-12-11T17:25 | `worker/K213-48638032819` | free worker (bot) | worker: K213 (code): pr |
| #481 | 2026-12-10T20:51 | `worker/K216-48638674081` | free worker (bot) | worker: K216 (code): pr |
| #483 | 2026-12-12T21:31 | `worker/R150-48643106422` | free worker (bot) | worker: R150 (research): research/cards/R150.md |
| #484 | 2026-12-10T21:26 | `worker/R149-48649259056` | free worker (bot) | worker: R149 (research): research/cards/R149.md |
| #485 | 2026-12-12T21:31 | `worker/R152-48657992008` | free worker (bot) | worker: R152 (research): research/cards/R152.md |
| #488 | 2026-12-11T11:46 | `claude/code-job-review-repair` | Claude Code | code_job: repair round after a reviewer rejection; 80-line cap checked by script |
| #489 | 2026-12-11T17:25 | `worker/K222-48778937430` | free worker (bot) | worker: K222 (code): pr |
| #490 | 2026-12-11T17:28 | `shift/facts-particle1-1212` | Claude Code (shift) | facts: or-particle1-free is false (delisted again 2026-12-11) |
| #491 | 2026-12-11T21:49 | `shift/propose-restart-cancelled` | Claude Code (shift) | owner-only: guard-merge — worker.yml restarts the proposer after a cancelled (timed-out) run |
| #492 | 2026-12-11T21:02 | `worker/Q94-48836793212` | free worker (bot) | worker: Q94 (code): pr |
| #494 | 2026-12-11T20:57 | `claude/drain-parked` | Claude Code (shift) | drain: settle machine-parked items by rule in the idle job (S1-F014) |
| #495 | 2026-12-11T21:13 | `claude/worker-watchdog` | Claude Code | schedules: worker watchdog on the hourly Cloudflare clock (S1-F016) |
| #496 | 2026-12-11T21:13 | `claude/owner-merge-lane` | Claude Code (shift) | tier: approved person-path PRs go to the owner's daily list (keyed-merge), not the Claude tier (S1-F |
| #500 | 2026-12-12T21:31 | `worker/K225-48877597994` | free worker (bot) | worker: K225 (code): pr |
| #501 | 2026-12-11T21:50 | `claude/zizmor-gate` | Claude Code | tests: zizmor workflow-security gate against a baseline (new findings fail) |
| #509 | 2026-12-12T21:32 | `worker/S1-03-48888185852` | free worker (bot) | worker: S1-03 (code): pr |
| #510 | 2026-12-12T21:32 | `worker/R155-48900220531` | free worker (bot) | worker: R155 (research): research/cards/R155.md |
| #517 | 2026-12-15T17:23 | `worker/K239-49061345317` | free worker (bot) | worker: K239 (code): pr |
| #522 | 2026-12-14T11:18 | `feat/p19-distill-optdigits-engine` | Antigravity (orchestrator-neon, owner-declared) | P19: zero-token plain-C optdigits distillation engine and store lineage |
| #523 | 2026-12-14T11:48 | `results/p19-distill-optdigits-2026-12-14` | Antigravity (orchestrator-neon, owner-declared) | P19 results: optdigits distillation run 49276723485, connectors 10/11, and author log |
| #524 | 2026-12-14T13:01 | `feat/p12-compose-cascade-engine` | Antigravity (orchestrator-neon, owner-declared) | P12: zero-token confidence-gated cascades (compose/) and store composition edges |
| #525 | 2026-12-14T13:23 | `results/p12-compose-cascade-2026-12-14` | Antigravity (orchestrator-neon, owner-declared) | P12 results: multi-task cascade run 49293364777, connectors 11/11, and author log |
| #526 | 2026-12-14T23:35 | `feat/s1-selection-spine` | Antigravity (plan-exec, model unexposed) | S1-06/S1-09/S1-10: selection spine modules and pre-registered replay |
| #527 | 2026-12-14T23:58 | `docs/s1-selection-spine-results` | Antigravity (plan-exec, model unexposed) | S1-06/S1-09/S1-10 results: record replay run 49420883563, README, and author log |
| #528 | 2026-12-15T01:15 | `feat/p19-distill-text` | Antigravity (plan-exec, model unexposed) | P19 text: lossless backoff-pruned C distillation, label-kn-lut candidate, and selector rename |
| #529 | 2026-12-15T01:35 | `docs/p19-distill-text-results` | Antigravity (plan-exec, model unexposed) | docs(distill,authors): record P19 text distillation results and lineage |
| #530 | 2026-12-15T11:25 | `feat/close-feedback-loop` | Antigravity (plan-exec, model unexposed) | feat(router,worker,store): close selection & lineage feedback loop |
| #531 | 2026-12-15T11:41 | `docs/close-feedback-loop-results` | Antigravity (plan-exec, model unexposed) | docs(router,store,worker): record close-feedback-loop results and author log |
| #532 | 2026-12-15T14:44 | `feat/system-connective-tissue` | Antigravity (plan-exec, model unexposed) | Unify system connective tissue across stages, store, views, and live audit |
| #533 | 2026-12-15T15:01 | `chore/closeout-system-spine` | Antigravity (plan-exec, model unexposed) | docs(readme,authors): record system connective tissue audit and author log |
| #535 | 2026-12-15T17:32 | `k201-scale` | Claude Code | K201: anomaly_scale experiment (free worker #493, finished) |
| #536 | 2026-12-15T17:35 | `closeout-notes-append` | Claude Code | closeout: shift notes go after the spec (cause of the #493 refusal) |
| #537 | 2026-12-15T17:39 | `k226-lateness` | Claude Code | K226: shadow scheduler lateness (free worker #498, finished) |
| #538 | 2026-12-16T17:25 | `worker/K250-49606120845` | free worker (bot) | worker: K250 (code): pr |
| #539 | 2026-12-16T17:25 | `worker/K253-49617016158` | free worker (bot) | worker: K253 (code): pr |
| #542 | 2026-12-16T04:14 | `fix/epistemic-and-provenance-hygiene` | Antigravity (plan-exec, model unexposed) | fix: epistemic hygiene, factorized selector feedback, and post-cutover spine gate |
| #544 | 2026-12-16T06:26 | `fix/guard-tier-provenance-and-worker-outcomes` | Antigravity (plan-exec, model unexposed) | fix(guards): wire ROUTER_OUTCOMES_JSON, slots.chain retry, and tier/workflow run-ID provenance |
| #545 | 2026-12-16T05:22 | `docs/epistemic-hygiene-closeout` | Antigravity (plan-exec, model unexposed) | docs: close out epistemic hygiene session and record author log |
| #546 | 2026-12-16T06:44 | `fix/wiring-visible-losses-failsoft-selector` | Claude chat (claude.ai) — no trailer; attributed by HANDOFF-chat-wiring-2026-12-16.md | wiring: research stage counts on no_claims; selector fail-soft on bad-shaped outcomes |
| #547 | 2026-12-16T07:50 | `fix/coder-haiku` | Claude chat (claude.ai) — no trailer; attributed by HANDOFF-chat-wiring-2026-12-16.md | coder: Claude Haiku 5.5 while OpenRouter credit is empty (owner merge: worker.yml) |
| #548 | 2026-12-16T09:45 | `fix/selector-circuit-breaker` | Claude chat (claude.ai) — no trailer; attributed by HANDOFF-chat-wiring-2026-12-16.md | slots: circuit breaker for pools whose recent calls all failed (dead paid OpenRouter tried before Ha |
| #549 | 2026-12-16T09:50 | `fix/replan-on-outcome` | Claude chat (claude.ai) — no trailer; attributed by HANDOFF-chat-wiring-2026-12-16.md | split: outcome -> goal (re-plan on new evidence; failed items with no parent become goals) — owner m |
| #550 | 2026-12-16T10:00 | `feat/department-budgets` | Claude chat (claude.ai) — no trailer; attributed by HANDOFF-chat-wiring-2026-12-16.md | ledger: department budgets (paced guarantees), a whole-system cap, and no billing for refused calls  |
| #551 | 2026-12-16T10:00 | `fix/queue-save-atomic` | Claude chat (claude.ai) — no trailer; attributed by HANDOFF-chat-wiring-2026-12-16.md | queue_ops.save: restore the queue when render.py refuses it (owner merge) |
| #552 | 2026-12-16T10:06 | `fix/review-repair-script-pass` | Claude chat (claude.ai) — no trailer; attributed by HANDOFF-chat-wiring-2026-12-16.md | code_job: script repair before the second review (from PR #488's measurement) — owner merge |
| #553 | 2026-12-16T10:21 | `feat/goal-completion` | Claude chat (claude.ai) — no trailer; attributed by HANDOFF-chat-wiring-2026-12-16.md | Goal completion: close a goal its sub-items achieved, behind an independent judge (owner merge) |
| #563 | 2026-12-16T13:38 | `worker/R163-49806913028` | free worker (bot) | worker: R163 (research): research/cards/R163.md |
| #566 | 2026-12-16T17:28 | `shift/split-orphan-deadlock` | Claude Code (shift) | split: orphaned sub-item no longer holds its parent busy |
| #567 | 2026-12-16T17:32 | `shift/run-one-sibling-import` | Claude Code (shift) | run_one: sibling imports work under python3 -I (K202 lost twice) |

**Other actors on the pilot branch since 12-10** (commit authors):

| author | commits | what |
|---|---|---|
| `exagium-worker` | 1,007 | worker 479, generator 130, `tier-claude-haiku-5-5` 78, splitter 74, classify 72, ... |
| `exagium-agent` | 39 | Claude shifts and chats via the App: queue edits, notes |
| Claude | 13 + 2 | — |
| 5kasgard | 8 | — |
| antigravity-plan-exec | 1 | — |

Open PRs older than 14 d: #157 (11-25), #259 (11-27), #268 (11-29), all by 5kasgard. PR #540 (R158) has been open since 12-15.
