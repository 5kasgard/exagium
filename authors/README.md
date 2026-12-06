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
- `summary`: concise summary of verified work
- `participants`: non-empty list of `{"author": "author:<slug>", "role": "author|verifier|integrator", "targets": ["pr:...", "item:...", ...]}` where every `author` references a card in `authors/cards/`
- `commits`: list of commit SHAs (optional)
- `files`: list of touched repository paths (optional)

## Git Commit & PR Trailers
Commits and PR descriptions authored or verified by agents include standard trailers:
```text
Authored-by-model: <model-or-agent-id> (<harness>)
Verified-by-model: <model-or-agent-id> (<harness>)
```
