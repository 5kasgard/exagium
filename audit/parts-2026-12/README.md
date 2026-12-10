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
