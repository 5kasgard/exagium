# distill (`distill/`) — Zero-Token Distillation & Plain-C Synthesis (`P19`)

Deterministic teacher-to-student distillation and algebraic C lowering for Forge classifiers (`queue P19`, `distill/` connector).

- **Zero dev/test leakage:** Every student fit and width/quantization/pruning selection uses the `train` split only (with an internal sub-split of `train` for selection), then meters the compiled binary on `dev` under [`counter/count.py`](../counter/count.py).
- **Optdigits (`optdigits.py`):** Emits self-contained `infer.c` (`static const` weights, pixel zero-skip, `float32` and fixed-point `int16` modes, `N=0` emits 0 bytes per `F053`).
- **Next-character text (`text.py`, `infer_kn_lut.c`):** Exact bottom-up DP + lossless backoff pruning folds `len <= 2` contexts into `lut1`/`lut2` and packs `len 3..6` into an 8-byte-aligned open-addressed `uint64_t` hash table (`MAGIC_KNL1`), cutting `label-kn` from `81,784.8` to `261.8` `Ir/item` (`0.0032×` / `312×` speedup) and `3,833,012` to `528,667` weight bytes at `1.0000` (`6,000/6,000`) agreement; promoted as formal candidate [`runner/candidates/label-kn-lut/`](../runner/candidates/label-kn-lut/).
- **`lineage.json` schema (`store/build.py` `ingest_lineage`):**
  - `teacher`: `"part:<teacher-slug>"`
  - `student`: `"part:<student-slug>"`
  - `rel`: `"distilled_into"` or `"derived_from"`
  - `task`, `split`, `agreement`, `ir_ratio`, `recorded_at`, `run_id`: optional provenance fields.
  Invalid `distill/*/lineage.json` files are recorded in `store`'s `skipped` table.
