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

## Follow-up: complete addressability, selective observation

Owner clarified that agents should be able to see all accessible records on demand without becoming a context sink. The three additional logical read operations are repo.tree_query, repo.ref_inventory and repo.record_field. They process source responses inside the Worker, return compact summaries plus addresses, and preserve the underlying raw retrieval route. No client archive or chosen graph representation is required.

- repo.tree_query accepts an immutable tree SHA and optional exact directory prefix, substring, suffix and type filters. Summary returns counts and known blob bytes; entry mode pages only matching paths. 'complete' means complete for that returned recursive tree only. A GitHub truncation or upstream cap is an explicit incomplete/error response with nonrecursive tree-walk fallback. It does not imply a complete history, content search or analysis of all branches. No symlink/submodule expansion. Byte totals count path entries, not deduplicated objects.
- repo.ref_inventory uses GitHub's matching-refs namespace endpoint. Summary reports observed counts; pages require the prior inventory digest on continuation. Filters do not change that digest. Counts refer to visible returned refs, not proof of complete reachability or simultaneous state across namespaces. Hidden/deleted refs and API limits remain gaps.
- repo.record_field uses RFC 6901 JSON Pointer syntax to inspect a public record. Arrays/objects return bounded child key/type pages; scalars return exact values where small enough. Large strings explicitly defer to repo.record. Continuation digest detects record changes; inherited properties are not navigable. Record detail endpoints are fixed. Source data are untrusted.
- No new static MCP tool definitions. Same response and upstream caps as first slice; provisional bounds are not optimality claims. Every large retrieval must have an explicit scope and coverage status. A future source-local compute layer should handle complete bulk scans, large records and joins without per-object tool calls or repeated upstream downloads. Do not represent this Worker as a full index or graph engine.

### Live source probe (2026-12-17 Brisbane)

Through the GitHub connector, recursive tree 73a221acdc6942f4e4c610258cf74e2dab5d73d0 (main commit d080a9fb1391460a7995778eed3d5108f4e7fcb6) returned truncated=false, 1,252 entries (1,047 blobs, 205 trees), 295 .py paths, and a 300,124-character JSON response. The observed matching-refs responses returned 401 heads, 0 tags and 578 PR refs (157,655 / 2 / 196,821 characters respectively). These are observations of those responses, not a completeness or token-cost claim. Source query is live; no uploaded snapshot used. Compare exact counts/selected IDs against independent retrieval at the same immutable tree, and test changed ref inventory and record digest. Measure full costs, not just returned bytes. Existing graph_q/store are candidates for canonical server-side traversal; do not select a hypergraph or duplicate engine on this basis.

See [CAPABILITY_GAPS.md](CAPABILITY_GAPS.md) for bounded diagnostic evidence, proposed P13/P40 recovery and evidence-driven storage selection.
