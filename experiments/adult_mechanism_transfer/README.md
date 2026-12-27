# Adult: bounded model-free search transfer pilot — negative result
Follow-up to runner/results/2026-12-24-no-model-search (source checked at a515782e8e8a3c5afeb826d4a1643b50db86368a). This is a direct-local experiment independent of the registered three-task rule; no guarded scoring, sealed test split, proposer or model call. No policy or production change.

Rule written before search, frozen.json before dev; 8 unique candidates per arm/cell, first 4 physically shared (12 actual fits per cell plus all-features control). Refit six selections and one control; C predictions equal Python predictions item by item. All 10 local measurements duplicated Ir at N=0 and 6513; baseline predictions also exactly match earlier local Q104/#845 evidence (source dffb80ec3031d8b65ab4b863931d736a1298dd84, same pinned Adult bytes); prior baseline binaries/weights are external artifacts, linked by hashes, not bundled here. Costs include framing, startup subtraction; local Cachegrind 3.24.0, not official runner comparable. Specialized C compiled using GCC -O3; baseline compiled in Q104. Shared trials make equal candidate budget, not equal measured CPU cost. No claim that 8/16/24-tree cells equal instruction cost. Training timer is exploratory only.

| arm | val correct / 5210 | dev accuracy | direct Ir/item |
|---|---:|---:|---:|
| random 8x2 | 4159 | 79.6714% | 309.27 |
| adaptive 8x2 | 4273 | 81.4985% | 313.44 |
| random 16x2 | 4315 | 82.4198% | 379.91 |
| adaptive 16x2 | 4302 | 81.9592% | 376.87 |
| random 24x3 | 4421 | 84.4926% | 434.57 |
| adaptive 24x3 | 4437 | 84.4158% | 561.37 |
| all 24x3 | see models.json | 85.2602% | 547.54 |
| existing Q104 label-tree | n/a | 85.7055% | 253.70 |
| label-linear | n/a | 85.2449% | 660.32 |
| majority | n/a | 75.4337% | 296.86 |

Adaptive vs random paired dev deltas (percentage points): +1.827 ± 0.338 SE; -0.461 ± 0.188 SE; -0.077 ± 0.298 SE. Descriptive, unadjusted. The Q104 tree directly dominates all seven new programs; even the all-feature control is lower by 0.445pp (SE 0.325) and more expensive. The rule does not require adoption. This rejects universal transfer of this modest grammar/search configuration, not all model-free search. Prior Adult dev baseline observations were known but did not choose the six settings.

Independent reviewer: no blocking bug in split, feature handling, ranking or freeze on exact inputs. Important inherited limitation: transfer/tasks.py adult encoder fits category indices and ordinal quantiles on all adult.data rows before tasks/build.py splits train/dev. This exposes upstream encoding to unlabeled dev covariates; pilot itself reads only train until freeze and fits its secondary bins/vocabulary on train prefix. Labels/dev outcomes not used for selection. Single seed, not equal measured CPU-time; nominal tree shapes. Mutation can reinsert removed features. Report no registered transfer pass/fail.

## Evidence preservation, not a redesign
dev.json carries all ordered predictions (little-endian bit packing, zero tail padding), framed prediction SHA-256, exact input/key digests, full paired counts and reproducible local instruction counts. manifest.json binds the native artifact set; verify.py replays scores/comparisons using pinned keys, also rejects a same-accuracy changed vector. This tests native capture, not authenticated execution or long-term retention. The manifest requires a trusted Git commit/digest, and inputs/baseline executables must still be recoverable from their source paths. No modification to the store: SQLite is already a derived index; legacy reconstruction and native evidence capture are distinct paths, not replacements. Storage observations are incidental to the computation here.

Reproduce with the exact pinned Q104 data and local baseline artifacts:
  python search.py /path/to/Q104/measure/adult
  python evaluate.py /path/to/Q104/measure /path/to/valgrind.bin /path/to/valgrind/libexec
  python verify.py /path/to/Q104/measure/adult

Re-running will change timings and potentially binary hashes; retain original evidence rather than overwrite it.
