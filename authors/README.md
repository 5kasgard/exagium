# Authors (`authors/`) — model and agent authorship cards

Conflict-free, git-tracked provenance for every LLM, model, and agent harness that creates, reviews, or integrates changes in `exagium` (`audit/fabric/README.md` rule 1; queue `P11`).

- One JSON file per entity or session so concurrent branches never conflict.
- Rebuilt into `store/forge.db` by `store/build.py` (`author_cards`, `contributions`, and `authored`/`verified`/`integrated` triples in `edges`) and validated on every PR by `store/test_store.py` in `.github/workflows/tests.yml`.
- Any author card or contribution log that fails validation is recorded in `store`'s `skipped` table as visible debt, never silently dropped.

## Schemas

### `authors/cards/<slug>.json`
- `id`: `"author:<slug>"` (must match the filename stem)
- `name`: display name
- `model`: exact model identifier string, or `null` when the host harness does not expose the exact model ID (never guessed)
- `provider`: provider string (e.g. `"google"`, `"anthropic"`, `"nvidia"`, `"openrouter"`, `"groq,cloudflare"`)
- `kind`: `"llm"` or `"agent-harness"`
- `harnesses`: non-empty list of harnesses where this model/agent runs
- `roles`: non-empty list of roles (e.g. `"author"`, `"verifier"`, `"integrator"`, `"proposer"`, `"coder"`)
- `first_seen`: `YYYY-MM-DD`
- `source`: exact repo path, run ID, or issue/session citation

### `authors/log/<YYYY-MM-DD>-<slug>.json`
- `id`: `"<YYYY-MM-DD>-<slug>"` (must match the filename stem)
- `started_at`, `finished_at`: ISO-8601 UTC timestamps
- `harness`: execution harness name
- `session_ref`: optional conversation/session/run reference
- `context_segment`: optional context boundary inside a conversation (e.g. `"initial"`, `"post-compaction-wave3"`, `"post-compaction-continuation-switch"`)
- `via_account`: optional Git/API credential boundary that executed the write (e.g. `"owner-github-oauth"`, `"github-actions-token"`, `"local-bundle-handoff"`) — needed because MCP/CLI tools write under the owner's single GitHub account
- `attribution_source`: optional evidence basis for the named model/agent: `"runtime-api"` (logged directly from the API/harness), `"owner-declared"` (named by the owner because the UI does not expose the selector), or `"unexposed-harness"` (model left unknown / `model: null`); any unknown value is recorded in `store`'s `skipped` table
- `summary`: concise summary of verified work
- `participants`: non-empty list of `{"author": "author:<slug>", "role": "author|verifier|integrator", "targets": ["pr:...", "item:...", ...]}` where every `author` references a card in `authors/cards/`
- `commits`: list of commit SHAs (optional)
- `files`: list of touched repository paths (optional)

## Shared GitHub Account, Unexposed Selectors, and Context Hypothesis
- **Single-account ambiguity:** Agents acting through MCP, `gh`, or GitHub OAuth write commits and PRs under the owner's GitHub identity, so git commit authors alone cannot separate human edits from specific models or harnesses. Every automated change records explicit authorship (`authors/log/` and commit trailers).
- **Unexposed model selectors:** Host harnesses (such as Antigravity) do not expose the active model identifier or mid-conversation model switches to the running model. When unexposed, do not guess: record `author:antigravity-plan-exec` (`model: null`, `"attribution_source": "unexposed-harness"`) until the host exposes it (`"runtime-api"`) or the owner declares the model (`"owner-declared"`).
- **Open hypothesis — model vs. context identity (owner, 2026-12-07; unmeasured — not established truth):** Two independent sessions of the same model can carry distinct prompt histories, compactions, and tool state. Context (`session_ref` + `context_segment`) may matter as part of agent-level identity when auditing or reproducing a specific change, while system-level capability evaluation aggregates across sessions by `model` and `harness`. Logging both separately in `contributions` lets future audits test empirically rather than assuming which boundary dominates outcomes or defects.

## Git Commit & PR Trailers
Commits and PR descriptions authored or verified by agents include standard trailers:
```text
Authored-by-model: <model-or-agent-id> (<harness>)
Verified-by-model: <model-or-agent-id> (<harness>)
Context-session: <session_ref>[#<context_segment>]
```
