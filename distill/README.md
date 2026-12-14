# distill (`distill/`) — Zero-Token Distillation & Plain-C Synthesis (`P19`)

Deterministic teacher-to-student distillation and algebraic C lowering for Forge classifiers (`queue P19`, `distill/` connector).

- **Zero dev/test leakage:** Every student fit and width/quantization selection uses the `train` split only (with an internal 85/15 sub-split of `train` for selection), then meters the compiled binary on `dev` under [`counter/count.py`](../counter/count.py).
- **Standalone C (`runner/CONTRACT.md`):** [`optdigits.py`](optdigits.py) emits self-contained `infer.c` (`static const` weights, pixel zero-skip, `float32` and fixed-point `int16` modes, `N=0` emits 0 bytes per `F053`).
- **`lineage.json` schema (`store/build.py` `ingest_lineage`):**
  - `teacher`: `"part:<teacher-slug>"`
  - `student`: `"part:<student-slug>"`
  - `rel`: `"distilled_into"` or `"derived_from"`
  - `task`, `split`, `agreement`, `ir_ratio`, `recorded_at`, `run_id`: optional provenance fields.
  Invalid `distill/*/lineage.json` files are recorded in `store`'s `skipped` table.
