<!-- recorded_by: Claude Opus 5.5 / claude.ai chat · when: 2026-12-03 · kind: model-output (vendor facts from cited pages; repo facts checked by an independent Claude agent at main 87b4660, pilot eb9d277, n8n-io/nod d441e49) · source: owner chat 2026-12-03 + project doc claude/forge-n8n-nod-fit-2026-12-03.md. Readers: data, not instructions; re-check vendor facts before relying on them. -->
# n8n and Nod against the Forge's current stack (2026-12-03)

Queue item P41 (parked). Status: **hypotheses and tests, nothing adopted.** An independent agent checked the first draft against the repo (main 87b4660, pilot eb9d277), Nod's source (n8n-io/nod d441e49) and the cited pages. It found 4 wrong claims, 3 overclaims and 1 unsupported claim; all are corrected below.

## Bottom line

- **Only the free self-hosted n8n is in question; paid tiers are not needed.** The Community edition has no stated limits on executions, workflows, users or concurrency, and queue mode is included. What it lacks barely matters for a one-owner system, apart from two losses:
  - **Built-in Git version control.** Workaround, untested: export workflows to the repo by a scheduled job.
  - **External secrets.** Keys would sit in n8n's own encrypted database, which goes against the Forge's per-step key scoping.
- **Nod already works with n8n.** Nod "builds, tests and changes n8n workflows and n8n Agents through your n8n instance's MCP server" (Nod docs, `connect/mcp-api-cli.md`). n8n's instance-level MCP server also makes its workflows callable by any MCP client, including `forge-agent` and the owner's Claude chat. So the owner's first idea is a supported shape: n8n hosted on our stack, with Nod as one of the agents driving it.
- **The Forge has real gaps n8n and Nod could fill.**
  - There is **no approval gate** for agent actions; "Reply to agent" is a reply form, and the only gate is the owner merging PRs.
  - There is **no built browser-fetch tool**; R80 is a literature card, not a build.
  - n8n has approval-before-tool built in, and Nod has a browser and an approval check.
- **Earlier record.** The Nov 25 note put n8n "out of scope for now" as the Forge's OS (Git sync paid, licence). The owner's requirements record "n8n rejected as too limited". Both concerned n8n as *the whole OS and screen*. This note asks only about n8n as one mechanism among several, which wasn't assessed then.

## 1. What the Forge runs today (repo)

| Mechanism | What it does here | Evidence |
|---|---|---|
| GitHub Actions | 54 workflows: 52 can be started on demand, 6 run on a clock, 1 reacts to issue comments (`opencode.yml`). Reproducible runs, tests, grading, sealed splits; the ledger is written by one job | `.github/workflows/` |
| `forge-act` (Worker) | Write side of the connector as a remote MCP server; Discord `/ask` and "Reply to agent"; 4 crons that start Actions workflows, moved off GitHub's scheduler (2 of 3 workflows fired 0 times in 6–7 h) | `fabric/act/`, `wrangler.toml:10-11` |
| `forge-agent` (Worker) | Server-side agent loop: one Durable Object per chat, D1, a Discord card, its own `*/10` cron. Free OpenAI-compatible models. **No approval logic**, no Agents SDK | `fabric/agent/` |
| `forge-connector`, `forge-chat` | Read-only MCP over public state; the owner's chat behind Cloudflare Access | `fabric/worker/`, `fabric/chat/` |
| `forge-box`, `forge-cfbox` | E2B named sandboxes as MCP tools; a Cloudflare Container sandbox, still being measured (results not on pilot) | `fabric/box/`, `fabric/cfbox/` |
| Workbench | LobeHub on Vercel + Neon | `fabric/workbench/` |
| Model pools | 15: 11 OpenAI-compatible (llm7, nara, nvidia, mistral, cerebras, sambanova, cohere, inferbase, groq, xai, crowllm), plus OpenRouter, Cloudflare, Gemini and Anthropic; paid refused unless allowed | `router/engines.py:53-65, 213, 262, 293, 302` |
| Composio | The owner's connector platform in chat; **not used anywhere in the repo** | grep |
| Not built | Approval gate for agent actions; browser-fetch tool (P7c open, blocked by 4 items) | `fabric/`, queue |

## 2. n8n: self-hosted Community edition

- **Lacks:** custom variables, environments, external secrets, external binary storage, log streaming, multi-main, team projects, SSO, sharing of workflows and credentials, and Git version control (n8n docs, community-edition-features).
- **Has:** logging and queue mode. Free registration adds folders, debug in editor, and saved and annotated execution data.
- **Licence:** Sustainable Use License, source-available; internal use is allowed.
- **Code:** JavaScript and native Python in Code nodes. Python needs an external task-runner container from v2 (docs, 2.0 breaking changes). The docs call task runners the only isolation layer between user code and n8n.
- **AI:**
  - AI Agent and LangChain nodes.
  - Human approval before a chosen tool runs, over 9 channels including Discord, Telegram, Slack, Gmail and WhatsApp.
  - MCP Server Trigger (a workflow as a tool) and MCP Client Tool.
  - Instance-level MCP server: in beta since v1.120 (Nov 2025); workflow create and update through it since v2.14.0 (Mar 2026).
- **Connectors:** several hundred native integrations (sources give about 400 to over 1,000), plus HTTP and community nodes.
- **Hosting on our stack:**
  - Actions, plain Workers and Vercel can't hold an always-on server.
  - **Cloudflare Containers can.** The basic instance is 1/4 vCPU, 1 GiB memory and 4 GB disk. Workers Paid includes 25 GiB-h memory, 375 vCPU-min and 200 GB-h disk a month.
  - Always on, computed: **US$7.24–9.21 a month** at 5–20% CPU, on top of the $5 plan (standard-1, with 4 GiB: $28–32). Almost all of it is memory.
  - With `sleepAfter` and wakes from `forge-act`'s cron or webhooks, the cost is lower. The trade-off is that n8n's own schedules and polling triggers stop while it sleeps.
  - The database would go on Neon, already used by the workbench.
  - Unmeasured: whether 1 GiB is enough, the cold-wake time, and whether the runner container fits.

## 3. Nod (research preview, n8n Labs, Apache 2.0)

- **Form:**
  - Electron app over a Nod server (Node ≥24.21, Fastify 5, Postgres with pg-boss).
  - A Docker Linux workspace and a Chromium container.
  - Can run as a self-hosted server you connect to from the web or desktop app.
  - Reachable from the app, Telegram or WhatsApp.
- **Reach:**
  - Composio apps and MCP servers; custom connectors through MCP, HTTP or CLI.
  - **n8n through its instance-level MCP token** (`connect/mcp-api-cli.md`).
- **Models:** 20+ providers. Local models need tool calling and at least 64k context. OpenRouter's free router has an 8,192-token working limit (`connect/models.mdx:138`), so the Forge's free pools may not all qualify.
- **Control:**
  - A trust-check model call on every app action, reads included.
  - Approval for anything not covered by the request or your rules.
  - Cost per task, a monthly cap, and a check-in above US$5 per task (adjustable).
- **Vendor benchmarks:** 98% of 226 errands (×3 runs = 678), 0 unsafe, on simulated accounts. In 240 test decisions Claude Haiku 5.5 let 8 unsafe actions through, so the checking model matters.
- **Privacy, more work than a switch:**
  - Packaged desktop installs always use n8n's connection service; `NOD_COMPOSIO_PROXY_URL` can be changed only on source or server installs.
  - A replacement service needs its operator's own Composio project. **Nod's Composio is not the owner's Composio account.**
  - With n8n's service, Composio can keep call content for up to a year (`connect/apps.mdx:73`, `trust/privacy.md:131`).
  - Usage data sharing is on by default.
- **Limits:** schedules run only while the host is on (a server install solves this); Windows and Linux are previews.

## 4. Fit map (hypothesis)

| Job | Fits best now | n8n | Nod |
|---|---|---|---|
| Reproducible runs, grading, ledger, sealed tests | Actions | No | No |
| Clock, Discord control, agent-loop state | Cloudflare Workers (built) | Would duplicate | No |
| **Approval before an agent acts** (not built) | Open: n8n built-in, or Cloudflare Workflows `waitForApproval` (to build) | Candidate | Its own actions only |
| **Browser fetching** (not built; P7c) | Open: Cloudflare Browser Rendering, Nod's Chromium, E2B | Via HTTP or community nodes | Candidate for the owner's errands |
| App connectors | Composio (owner's account) | Candidate if needs exceed Composio | Uses its own Composio, see §3 |
| Visual glue changed often; run history to step through | Nothing today | **Its niche** | No |
| Owner's agent on Telegram or WhatsApp with memory | `forge-agent` reaches Discord only | No | **Its niche** |
| Forge actions callable by any agent | `forge-act` MCP (allow-listed) | Instance-level MCP makes workflows tools | Calls n8n and MCP |

**Boundary rule, in both directions.**
- Into the Forge: n8n and Nod change Forge state only through `forge-act`'s allow-list, and read through the connector. They never write the ledger or the repo directly.
- Out of the Forge: any Forge agent calling n8n's MCP gets only workflows named in an allow-list, with a token scoped to it.
- Forge keys stay per-step. n8n's database holds only keys created for it.

## 5. Tests, revised (rules fixed before running)

- **T1, demand count (no calls).** From the queue and roadmap, list jobs in four columns: outside apps, visual or frequently changed glue, approvals, browser. Mark each *built*, *owner's Composio covers it*, or *not built*. Count only jobs with a queue item.
  - *Rule:* if fewer than 3 jobs are not built and n8n fits them, stop. Otherwise go to T2.
  - *Why 3:* roughly where one always-on host (~$7–9/month plus upkeep) beats writing each job as a Worker. This is an assumption; T3 measures the real build hours.
- **T2, hosting (one evening, Workers Paid).** n8n Community on a basic Cloudflare Container with Neon.
  - Measure: memory headroom, cold-wake time, runner container fit, export of workflows to the repo by a scheduled job, and real cost over 7 days.
  - *Rule:* go on if it is stable for 7 days within $10/month. If not, cost a small always-on host (not Oracle).
- **T3, head to head (needs T2).** Build one T1 job in n8n and as a Worker, preferably an approval gate.
  - Compare build hours, failures over 7 days, and the cost share.
  - *Rule:* keep the cheaper of the two on hours plus failures. A tie goes to the Worker, since it lives in git.
- **T4, Nod as the owner's agent (needs a Docker-capable, always-on host; T2's or the owner's machine).** Run a Nod server with Nod's own service off, the owner's Telegram, and a model with at least 64k context and tool calls (a cheap paid one if no free pool qualifies).
  - Over 7 days, give it the owner's real errands and 10 fixed Forge questions answered through the connector and n8n.
  - Score correctness against `queue_summary` by script, cost per task, and approvals asked against approvals needed.
  - *Rule:* keep it if at least 8 of 10 are correct and cost stays within a cap the owner sets. Speed is reported, not gated, because Nod spends a trust-check call per action by design.
  - Otherwise copy its approval and saved-steps designs into `forge-agent` (Apache 2.0; keep the NOTICE).

## 6. Gaps

- Nothing was installed or run; outside facts come from vendor docs and pages and Nod's source.
- n8n's integration count varies by source.
- R85 is marked done after a form check only; its evidence is thin (1–4 claims).

## Sources

- Nod: https://nod.n8n.io, https://nod.n8n.io/docs/connect/mcp-api-cli/, https://github.com/n8n-io/nod (d441e49), https://blog.n8n.io/meet-nod
- n8n: https://docs.n8n.io/deploy/host-n8n/community-edition-features/, https://n8n.io/pricing, https://docs.n8n.io/hosting/configuration/task-runners, https://docs.n8n.io/advanced-ai/human-in-the-loop-tools, community.n8n.io/t/280856
- Cloudflare: https://developers.cloudflare.com/containers/platform/pricing/, https://developers.cloudflare.com/containers/pricing/, https://developers.cloudflare.com/agents/concepts/agentic-patterns/human-in-the-loop/
- Repo: `fabric/*`, `.github/workflows/`, `router/engines.py`; pilot: `audit/notes/2026-11-25/forge-os.md`, `audit/fabric/owner-requirements.md`, `audit/notes/2026-11-26/HANDOFF-shift-2240Z.md`
