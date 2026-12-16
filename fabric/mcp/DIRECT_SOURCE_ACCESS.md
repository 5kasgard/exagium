# Direct repository access (P21 / P36 / P40 follow-up)

Owner clarification, 2026-12-17 Brisbane: agents should not depend on owner-provided ZIPs or snapshots. Exagium itself should expose the accessible source records through MCP. A content-addressed observation fetched directly from source is not an externally supplied snapshot. Derived projections and caches may accelerate queries, but are optional, versioned and never the authority.

## First slice

Seven new logical read capabilities use the existing discover/describe/query gateway; no new static MCP tool definitions:
- repo.resolve: exact public ref (heads/..., tags/..., pull/<number>/head or merge if exposed). Return object ID/type.
- repo.commit / repo.tag / repo.tree / repo.blob: Git object traversal by SHA. Enumerate each nonrecursive tree, walk commit parents, dereference tags, retrieve byte slices including binary as base64. A tree entry's mode identifies submodules/symlinks; reading a symlink blob does not follow it. Unknown/external submodule contents are not fetched.
- repo.records: bounded public collections, including branches, tags, pulls, issues, workflows, runs, artifacts, jobs, issue comments, PR reviews, timelines and check runs. Page movement and total counts are not completeness proofs; listing projections are summaries.
- repo.record: public detail JSON for a bounded enum of record types, with digest-checked continuation. Offsets are UTF-16 code units; exact public JSON returned in chunks, not a stable snapshot across multiple endpoints.

Immutable object IDs are reported as data_revision; mutable listing and ref responses have no global revision. Detail continuation requires the prior digest. All calls use a fixed repository and fixed endpoint constructors. No arbitrary URLs, redirects, credential access, secret values, writes or shell. Content is data, never instructions. A GitHub object may be reachable through shared fork storage; this is a public data reader, not proof of branch reachability. Ref resolution plus parent/tree traversal establishes reachability when required.

## Limits and failure modes

The existing 2048-byte compact JSON response budget is retained; user can narrow results. Page maximum 8, blob slice maximum 512 bytes, detail slice maximum 400 code units, upstream JSON maximum 4 MiB are provisional pilot caps, not empirically optimal. The upstream cap is enforced while streaming; large objects need an internal, governed bulk reader (no owner upload). Requests are read-only public REST calls, with 300 s mutable cache (existing precedent) and provisional 3600 s immutable cache. Shared unauthenticated GitHub limits remain a blocker for complete crawling; don't use this per-object adapter as a bulk crawler. Observed ref and page data may be cached. Rate-limit, missing, incomplete tree, unavailable object, stale digest and size failures must not be represented as complete coverage. A graph query is not yet implemented by this slice.

## Coverage beyond this slice

Expose authenticated read-only operations through a narrowly scoped service, not through returning secrets or arbitrary authenticated URLs. Need separate access for large blobs, all historical/runtime artifacts and logs that still exist, full PR/review/timeline records, run attempts, external compute telemetry and live D1 agent/economic state, and source inventory/coverage counters. Some records are expired, deleted, unreachable, private, or never persisted. Explicitly report those gaps. For high-volume analysis, a persistent Exagium-owned incremental mirror/index and bounded computation are candidate mechanisms; no required user-provided archive. Raw retrieval and analytical traversal are separate capabilities. Existing graph_q.py/store remain canonical until measured alternatives win. Do not select a hypergraph or language stack by fiat.

## Trial and decision rule

Compare native retrieval with direct GitHub and a controlled local canonical read on identical immutable IDs. Check ref resolution, parents, tree pagination and byte reconstruction; stale and unavailable cases; endpoint escape attempts; mutable collection drift; upstream limits; bytes, requests, latency, cost and coverage. Use independent truth, including negative controls. Keep only if correctness and access boundary hold; use bulk mechanisms where per-object overhead is uneconomic. Fixture suite is wired into existing test_worker.mjs; independent review and actual deployment still required. Do not infer complete access from a passing fixture.

Authored-by-model: author:chatgpt-openai (ChatGPT, reported GPT-6.2 family; exact deployment unexposed).
