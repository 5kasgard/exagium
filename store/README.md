# store/ — the knowledge store (queue P11, smallest version)

One SQLite file rebuilt by script from the repo's own records; never hand-edited, never the source of truth (the
records and the ledger are). Delete it and rebuild: nothing is lost.

    python3 -I store/build.py .            # writes store/forge.db (not committed)
    python3 -I store/query.py              # wins per task, coverage of outside problem kinds, debt
    python3 -I store/seed.py               # refresh store/seeds.json from Hugging Face and OpenML

- **What goes in:** task cards, hand-built candidates, runner results with per-item scores, the free proposer's
  `result.json` files (proposals branch), and outside problem kinds (`seeds.json`: Hugging Face's model pipeline
  tags, OpenML's task types, with source URL and hash of what was fetched).
- **Status is derived, not set:** seeded (outside list only), stubbed (exists, never scored), evaluated (scored).
- **Debt is counted, not hidden:** every record not ingested is a row in `skipped` with its reason.
- **First test (P11):** one query answers "which part wins on which items of which task, at what cost". It does;
  first reading in the README's Progress table (2026-12-02). Any-part-right is a ceiling, not a result.
- **Not yet:** experiment results (`experiments/`), router benches, research cards, per-item scores of proposals
  (not kept on the proposals branch), edges between parts (derived-from, distilled-into), plan forecasts.
