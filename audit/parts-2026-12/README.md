# Repo sweep for P26 (2026-12-11, owner: sweep all repos for what could be integrated or tested, by free agents)

This public copy holds only the public repos. Cards from the owner's private repos stay out of this repo.

- **S1 cards (script):** `inventory.py` -> `cards.jsonl` covers rabbithole, gnomon, polymechania and mycel.
  - Rabbithole's code comes from `product-upload.zip` on branch agent/field-product-0.18.0rc3; its main branch is a README only.
  - polymechania's bench/ (661 files) is left out of matching.
- **S2 candidates (script):** `s2.py` ranks the cards for each of 104 open items with BM25 (`worker/repo_index.rank_bm25`).
  - File and RabbitHole module names are removed from the item text first.
  - Rule, fixed first on P26: only 2 of 4 controls landed in the top 5, so the ranking was not trusted and S3 judged the top 20.
- **S3 + S4 judges (free models, two families):** `s3_prompts.py` built 12 prompts of 9 items x 20 candidates.
  - They ran through review.yml on openrouter nemotron-3.5-super-vl:free and on cloudflare gpt-oss-120b.
  - GLM-5.3 via NVIDIA timed out on every call. Groq refused the prompt size (8k TPM).
  - `s3_score.py` -> `s3_both.json` keeps the pairs both families chose. **All 4 known-answer controls were picked by both** (P26a tether, P26c calibration, P26e experiment, P26g provenance).
- **Not yet:**
  - S5: one pre-registered port test per kept module.
  - The reverse sweep: modules that no open item asked for.
  - `rabbithole/ir.py`, the owner's graph = matrix = vector = file memory, never reached a top 20. It is noted for P24 because the owner pointed at it, not because the sweep found it.

## Reverse sweep (all eligible public modules, 2026-12-11)
- **Gap closed:** the first pass skipped gnomon `bench/` (49 documented experiment modules) and polymechania `bench/` by
  mistake, and mycel's C core (`dcore.c`). Now every non-test module of the four public repos is covered: 242 modules
  (rabbithole 99, gnomon 75, polymechania 41, mycel 27). Polymechania's `bench/archive` and `solutions*/` folders stay
  out because they hold model-written answer files, not code to reuse.
- **Judging:** `s3r_prompts.py` built 21 prompts of 12 modules x all 111 open items. They ran through review.yml on two
  families: NVIDIA nemotron (nvidia or openrouter) and gpt-oss (groq). Failed replies were re-run until all 21 prompts had
  both families. The runs are in `reverse_judge_runs.txt`. Controls picked by both families: 3 of 4 (calibration,
  experiment, tether). provenance -> P26g was picked by one family only.
- **Result** (`s3r_both.json`, `final_pairs.json`): 73 agreed pairs over 50 modules. Combined with the forward pass:
  131 pairs over 81 modules. Only **13 pairs were found in both directions**. That low overlap says single judgements are
  noisy, so the 13 are the most robust: polymechania cards.py -> P20a, P20c; plan.py -> P20c; rabbithole tether -> P26a,
  calibration -> P26c, experiment -> P26e, routing -> Q101; gnomon ledger.rs, query.rs, `__main__` -> P25; json.rs,
  store.rs -> K208; `_jcs.py` -> Q74.
