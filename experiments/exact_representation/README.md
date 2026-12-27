# Exact representation rewriting — consequential tradeoffs, not a universal winner
Follow-up to regional composition #876, head 1fdc426e7e4e32d6d70dc3f165e0cbd3ab0151b1. All task inputs and frozen predictions from that draft. No model call/retrain/official test/guarded runner/policy change. Rules fixed before each stage; later stages informed by measurements in earlier stages. Dev is exact regression, not generalization evidence. All measurements direct local, Cachegrind 3.24 with pinned cache configuration, repeated. Results are instruction counts for these implementations, not physical time/energy. Actual outputs identical byte-for-byte to prior models.

## Three exact rewrites + original
The original trained region-specific expert uses four integer likelihood tables and class priors. Subtract each vector's first class value (including priors) to represent relative logits, preserve first-class tie order. Single-class expert becomes constant. Exact for all inputs: verified integer bound and reconstruction for all 256 byte values in every table. Dense relative uses int16; local dictionary uses one byte index per input and per-table uniques; shared dictionary interns exact vectors of same length across the entire model. No semantic reuse implied by numerical equality.

| uniform model | original bytes | dense relative | local dict | shared dict | shared savings vs original | original Ir/item | shared Ir/item |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adult | 132032 | 33548 | 21590 | 21368 | 83.82% | 276.86 | 322.92 |
| Digits | 382376 | 158659 | 27757 | 27395 | 92.84% | 331.27 | 393.57 |
| Text | 1629992 | 782163 | 156377 | 148719 | 90.88% | 642.00 | 825.90 |
| Anomaly | 99200 | 17004 | 10098 | 9918 | 90.00% | 362.78 | 406.45 |

Global interning adds only 1.03%, 1.30%, 4.90%, 1.78% savings over local dictionaries (same layout/runtime). Independent reviewer traced real across-region shared vectors in Adult (42) and anomaly (3), NOT digits or text; remaining savings from multiple tables in same region. Most progress came from change of coordinates and redundancy elimination, not interregional sharing. No-expert gated Adult/anomaly grow from 448 to 460 bytes and are slightly slower. All 8 model/variant combinations and 4 representations (32 measurements) in measured.json. For exact no-specialist cases there is no gain. No production selection.

## Different representation at rest and in use
Keep same shared dictionary artifact; expand relative vectors to int32 (including zero reference) at load. Preserve predictions. Runtime tables and compact file coexist in memory: expanded_table_payload_bytes is only tables, not RSS. Startup includes validating, materializing, and teardown; original validates all original int32 entries, compact int16 bound intrinsic. Not pure decompression-cost comparison.

| Uniform model | original recurring Ir/item | shared direct | shared materialized | materialized dense payload bytes |
|---|---:|---:|---:|---:|
| Adult | 276.86 | 322.92 | 282.19 | 131072 |
| Digits | 331.27 | 393.57 | 337.41 | 380928 |
| Text | 642.00 | 825.90 | 649.27 | 1626112 |
| Anomaly | 362.78 | 406.45 | 366.61 | 65536 |

Materialization brings recurrent instruction cost within 1–2.2% of original for uniform models, not below original. At original dev N direct shared had lower total counted Ir than materialized, including text. Gated variants measured too; see materialized.json.

## Actual synthetic cyclic 32768-record batch (uniform only)
No accuracy inference; repeated exact pinned dev input in fixed cyclic order, checked exact repeated predictions. Total instructions including startup/teardown; two reps each:

| Task | Original | Shared direct | Shared expanded |
|---|---:|---:|---:|
| Adult | 9451199 | 10837030 | 10150970 |
| Digits | 11546325 | 13031044 | 12244076 |
| Text | 24030211 | 27324546 | 23069259 |
| Anomaly | 12163699 | 13474989 | 12492819 |

Materializing beats shared direct in all four synthetic batches; only text also beats original total (4.0% lower). Same frozen computation, different storage/use/workload conditions. Repeated inputs not normal distribution; no extrapolation to throughput, peak memory or unseen tasks. Fixed synthetic workload after prior observation, not blind test.

## Review
Independent decoder checked all 24 compact binaries, 199680 actual lookup rows, 2328576 int16 components, all tree/gate/class/prior identity and arithmetic bounds; independently ran all 32 executable combinations + empty N, and spot-ran text original/shared Cachegrind with Ir/item agreeing within .006. Absolute startup totals vary slightly by environment. Materialized all eight direct executions independently checked, payload/count arithmetic and spot text Cachegrind within .003. Batch review independently rebuilt input and expected bytes and reran all 12 configurations (393216 exact prediction comparisons), checked all 24 recorded replica arithmetic; no separate Cachegrind batch rerun. No blockers. Code is x86/GCC direct experiment, no production portability claim. The redundant packed weight archive was removed from the proposed tree; compact.py reconstructs all 24 files byte-for-byte using the frozen source models. Their individual hashes and sizes remain in rewrite.json; original archive hash remains in the earlier commit. Verify regenerates all files in memory and checks their recorded hashes, sizes, stats and preserved arithmetic, not execution attestation.

## Reproduce in scratch
With dependency regional_composition from #876 (unpack its compressed models only if needed; original variant weights can be reconstructed with evaluate.pack) and exact local pinned Q104 measurement data. Direct only.
    python compact.py /path/to/regional_composition
    python measure.py /path/to/regional_composition /path/to/Q104/measure /path/to/valgrind.bin /path/to/valgrind/libexec
    python materialize.py /path/to/regional_composition /path/to/Q104/measure /path/to/valgrind.bin /path/to/valgrind/libexec
    python batch.py /path/to/regional_composition /path/to/Q104/measure /path/to/valgrind.bin /path/to/valgrind/libexec
    python verify.py /path/to/regional_composition
Original uniform weights must be present for batch.py; generate them via #876 evaluate.pack from stored model if not retained. Never overwrite historic result files on evidence branch.
