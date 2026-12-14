# compose/ — Zero-Token Confidence-Gated Cascades (Queue P12)

Deterministic, zero-LLM-token multi-stage model composition in plain C (`runner/CONTRACT.md` compatible), reusing verified `distill/` models and `runner/candidates/` baselines:

- `compose/cascade.py` (stdlib): internal training-split margin calibration (`calibrate_threshold`, zero dev/test leakage), cascade evaluation & McNemar diagnostics (`cascade_stats`), and accuracy-cost Pareto filtering (`dominates`, `pareto_front`).
- `compose/infer_linear_gbdt.c` + `compose/linear_gbdt.py`: generic `MAGIC_CAS1` (`0x31534143`) plain-C Stage-1 `label-linear` (`0x54424C31`) -> Stage-2 `label-gbdt` (`0x31544447`) cascade binary for any fixed-byte tabular/label task (tested first on `adult`).
- `compose/optdigits.py`: emits a standalone zero-skip `f32` plain-C Stage-1 distilled student (`D -> H -> C`) -> Stage-2 folded `exact_f32` (`D -> H1 -> H2 -> C`) cascade for `optdigits`.
- `compose/*/lineage.json`: composition provenance records (`rel: "composed_of"`) ingested into `store/build.py` as bidirectional `composed_of` / `composed_into` edges.
