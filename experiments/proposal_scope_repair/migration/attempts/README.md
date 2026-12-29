# Stage 3: separate the missing history by evidence strength

Read-only follow-up to the 2,066 vector reconstructions in the parent
migration directory. Source archive f36ce9b4abd70b47ad1dc98ead4a10c3d14b00f6;
#852's scoped allocator integrated source a515782e8e8a3c5afeb826d4a1643b50db86368a.
No candidate execution, model calls, test split, archive writes, policy
activation or deployment.

## Provenance

The proposals branch's first-parent history at the pin is linear (3,141
commits, zero merges). Every one of the 9,254 archived result.json files
has a latest content-writing commit with subject `proposals: propose-<run>`.
All 3,119 unique actual write runs are found in the frozen workflow metadata.
The write-run method agrees with **all 2,066** earlier verified peritem score
runs, including rescores. Compare raw archive blob identity with the exact
latest Git diff object for results, replies, prompts and logs; never infer an
actual score run from the proposal name. The actual score path default
checkout, task validation, judge and archive-write operations were verified
across 13 workflow versions and 10 runner versions (307 historical heads,
64 unique source blobs). Source SHA1 verifies Git object binding; SHA256 binds
archive records and metadata. Result commit timestamps are checked inside the
corresponding successful first-attempt score run for admitted measurements
and candidate faults. This is reconstruction, not original raw eval JSON.

## Evidence classes (partition of every archived record)

| Class | Count | Meaning |
|---|---:|---|
| Vector | 2,066 | Full previously verified key/prediction/counter bindings |
| Scalar with counters | 1,595 | Exact write source and original own N/0 counter pair; plausible binary mean/SE, output SHA and cost, no prediction bytes |
| Candidate/generation fault | 2,288 | Actual reply + prompt same data; 2,214 named same-run process failure logs, 74 nonempty unusable replies (66 truncations, 8 other malformed generation) |
| HTTP 200 no delivered candidate | 36 | 13 explicit length, 10 stop with null usage, 13 no retained finish reason; distinguish from tested failures |
| Non-200 no reply | 2,804 | Provider errors; not a failed idea |
| Not scored | 227 | 126 missing reproduce JSON, 99 missing dev JSON, 2 no reason |
| Scalar source only | 202 | Actual write checkout established but missing unique counter pair; no vector |
| Unresolved | 36 | Incomplete or conflicting evidence; 32 known task, 4 unknown task |

The 1,595 scalar rows are **not** new scores and cannot enter per-item
composition or diversity queries; no actual output bytes are reconstructed.
Process-failure evidence is not proof of a failed algorithm on scored items.
Nine process-log failures re-use an earlier reply/prompt from a rescore,
with the prompt's data matched and the failure log/run bound to the actual
result-writing commit. The 36 status-200 no-content responses were separated
after independent review. The old allocator counts them as misses; a stricter
alternative omits them from mechanism-selection history (not an outage).
No assumption that a truncated/missing answer tests an idea.

5,985/6,219 originally allocation-eligible known-task records now have
stronger evidence under the inherited policy: 5,630 current, 355 older
(225 anomaly vectors, 130 anomaly candidate faults). 202 scalar-source-only
and 32 known-task unresolved remain. Strictly excluding the 36 empty-200
records leaves 5,594 current attempts/measurements; excluding all 110
extraction/generation failures leaves 5,521 current records. These are historical
reconstructions, not automatic admission or proof of production readiness.

## Read-only decision sensitivity

The same scoped arms.histories/arms.decide code, using archived valid flags
and proposal-ID order (not event-time order), yields:

| Evidence supplied | Window | Adult | Anomaly | Digits | Text |
|---|---:|---:|---:|---:|---:|
| Vectors only | 446 | 82.646% | 11.926% | 3.016% | 2.412% |
| Vectors + counter-bound scalar | 550 | 1.196% | 97.994% | 0.394% | 0.416% |
| Above + verified faults, inherited empty-200 rule | 864 | 0.398% | 96.418% | 3.064% | 0.120% |
| Above + weak source-only scalar sensitivity | 864 | 0.398% | 96.418% | 3.064% | 0.120% |
| Strong evidence, exclude all 36 empty-200 responses | 864 | 0.344% | 96.788% | 2.758% | 0.110% |
| Exclude all 110 extraction/generation failures | 852 | 0.366% | 96.648% | 2.872% | 0.114% |

50,000 seeded draws per row through the actual router selector;
worst-case sampling SE <0.23 percentage points. The selector has no decay
argument in this path, so exact recent-window success/failure counts are
sufficient. All four arms remain active in every scenario. Adding the weak
202 scalar rows changes older frontier hits but not the recent-window
sufficient statistics. These are conditional counterfactual allocations,
not observed production decisions or prospective performance gains.
The near-96% concentration on anomaly is a concrete risk to inspect before
activation: reward definition, scarce exploration, task and compute cost
differences, missingness and drift. Do not lock in this concentration as a
goal just because the evidence recovery passed.

## Reproduce

Use the prior migration's `reconstruct.py` to generate the exact
vector-audit JSON (pinned SHA256 in audit_attempts.py). Unpack
`attempt_runs.json.gz` and `attempt_trees.json.gz` into scratch; fetch the
64 blobs via the parent's `fetch_blobs.py`. Clone the proposals branch
with no checkout and blob filtering, and clone main for source-tree checks;
the pin must be in each appropriate branch's Git history. Use the exact
source and archived tarball from the parent migration.

```sh
PYTHONPATH=.. python audit_attempts.py /tmp/proposals.tar.gz \
  /tmp/attempt_runs.json /tmp/attempt_trees.json /tmp/source-blobs \
  /path/to/scoped-repo /path/to/main-git /path/to/proposals-git \
  /tmp/reconstruction.json /tmp/attempt-audit.json
python selection_sensitivity.py /tmp/attempt-audit.json \
  /path/to/scoped-repo /tmp/selection-sensitivity.json
```

Independent reviewer reproduced all 6,187 scoped rows, actual write/run
bindings, per-task scopes, all 1,595 counter pairs, fault hashes, and eight
direct log fault controls. Reclassification of empty-200 avoids a genuine
counterexample. The compressed row manifests contain source/result/prompt/
reply/log/counter hashes, no raw outputs or provider reasoning. Recheck exact
live row hashes in any future migration before admitting results. No
production policy change; the prior registered history-trial boundary
still governs when to activate.

## Cross-mechanism reference challenger — measured decision effect

Read-only sensitivity with the four development-scored programs from
`runner/results/2026-12-24-no-model-search/dev.json` as additional anomaly
references. Their exact four train/dev digests, checker and parser are
current compatible. The original preregistered trial used 8,000 training-
side search programs; no language model ran during search, but the feature
grammar was written by a model once. No test split touched in that trial or
here. The four search references are not admitted under the currently
registered cross-task adoption rule, which stays unchanged.

Of **395 archive-valid current-cohort anomaly measured proposals**, all
395 are covered by at least one of the four searched programs under the
existing `arms._covered` rule (reference accuracy >= proposal accuracy
minus proposal SE and reference marginal Ir/item <= proposal marginal
Ir/item). This is tolerance-based coverage, not strict Pareto dominance
or a new paired significance claim. Zero uncovered in the observed cohort.
740 compatible attempted outcomes under inherited policy, ten conditional
historical reward hits with only label-family references, zero if the four
searched programs are included in this hindsight reference set. The 864
window stays unchanged and anomaly remains active (740 < 864). Actual
selector, same 50,000 draws/seed: anomaly 48,209 -> 1,236 (96.418% -> 2.472%);
digits 1,532 -> 35,315; adult 199 -> 9,792; text 60 -> 3,657.
No execution or new score. This exposes a missing cross-mechanism
reference connection; it does not settle the three-task search experiment,
retire anomaly, or justify immediate policy activation.

```sh
PYTHONPATH=.. python mechanism_reference.py /tmp/proposals.tar.gz \
  /tmp/attempt-audit.json /tmp/attempt_trees.json /tmp/source-blobs \
  /path/to/scoped-repo /tmp/mechanism-reference.json
```

The full `attempt-audit.json` input here is the generated audit including
the uncompressed row map (not the smaller checked-in aggregate; reconstruct
it with audit_attempts.py). The challenger first reproduces the registered
scenario exactly and then changes only its reference list.

Independent mechanism-reference review: re-decoded the four dev vectors,
recomputed means/SE and N/0 Ir deltas, reconstructed exact current scope,
and reproduced all 50,000 draws using actual histories. Stronger result:
all 395 also have a measured search reference with **mean >= proposal mean
and Ir/item <= proposal Ir/item**, without the SE allowance. The local
challenger was extended and rerun to record this direct weak Pareto
coverage count (same 395/395). The existing cross-task trial rule remains
unchanged and future allocation must account for task value, transfer and
exploration rather than simply favouring the next arm.
