# P19: compact representations without re-training the decision function

Measured 2026-12-26, GPT-6.2 / ChatGPT. Exploratory read-only experiment on current-main source commit `6c7947dd6bb7932543d3085321c420e09d7e1aeb`. This is a follow-up to P19 (original experiment run 49436586627), not a replacement for the registered P19 verdict.

## Question and result

The existing KNL1 text distillation has 28,765 occupied slots in a 65,536-entry table; half size gives 87.8% load and was rejected before timing by the exploratory <=80% occupancy rule. Instead retain all 65,536 positions, exact hash, probe sequence, keys, classes and short-context LUTs, but change the physical representation of occupied slots.

- **Index16:** uint16 slot-to-dense-entry directory (0 means empty), plus contiguous uint64 entries.
- **Bitmap rank:** occupancy bitmap plus per-block prefix counts and contiguous uint64 entries. Rank within a 64-bit block finds its entry; exact keys still checked.

| Layout | Weight bytes | vs exact KNL1 | Dev agreement | Stress agreement |
|---|---:|---:|---:|---:|
| Exact KNL1 (unchanged runner) | 528,667 | 1.000 | reference | reference |
| Index16 | 365,579 | 0.692 | 6000/6000 | 20000/20000 |
| Bitmap rank | 246,795 | 0.467 | 6000/6000 | 20000/20000 |

All 65,536 serialized slots and the LUT/vocabulary tails decode exactly. All four train/dev hashes match the original card. Baseline dev accuracy = 0.5156667. No formal test split sampled/scored. Both storage/function controls pass.

Native wall-clock timing includes launch/I/O and uses 150,000 repeated dev items, 15 alternating paired runs per flag set, repeated once. Ratio = median of paired candidate/baseline times. Guardrail = <=1.20x (exploratory, not a calibrated meter).

| Layout | -O3 run 1 / 2 | -O3 -march=native run 1 / 2 |
|---|---:|---:|
| Index16 | 0.845 / 1.002 | 1.117 / 1.226 |
| Bitmap rank | 1.255 / 1.180 | 1.128 / 1.147 |

**No unconditional speed or Pareto claim.** Timing is variable; index16 misses its native guardrail in the repeat, bitmap rank misses its portable guardrail initially. A lower-memory representation is demonstrated; whether it improves the full cost frontier needs the existing Forge counter and actual hardware/cache regime. No production candidate, runner, store, workflow, task, agent or deployed service changed.

Reproduce with the pinned corpus from `transfer/tasks.py` and NumPy, C compiler:

```sh
python3 -I distill/p19_compact/probe.py --corpus /path/to/tinyshakespeare.txt --work /tmp/p19-compact
```

Only the first 90% corpus selection is sampled exactly as in the current builders; the train/dev record hashes must match the card or the experiment aborts. `result.json` contains both exploratory sets of timing pairs, source blobs, provenance and limitations. The code is a local prototype limited to table geometry supported by the tested input (little-endian x86_64, 16-bit dense index fits); not an untrusted format parser or replacement candidate.

Next substantive question: under the existing calibrated counter and real hardware, which representation reduces memory traffic / latency and total cost at different batch sizes while retaining the function? Keep both rivals, do not assume a winner. Then assess whether static-dictionary compaction transfers to other distilled mechanisms.
