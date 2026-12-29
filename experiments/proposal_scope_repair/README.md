# Preserve the identity of measured evidence through the proposer and store

Source: initial main `a65ce988115b496f221ffe2b6dc682fab34ea676`, integrated with main `a515782e8e8a3c5afeb826d4a1643b50db86368a` (preserves the concurrently merged history trial), proposals
`f36ce9b4abd70b47ad1dc98ead4a10c3d14b00f6`. Follow-up to Q104 and
the measured mixed-anomaly history in #845. No data generation, scoring,
paid calls, queue changes or production deployment in this investigation.

## What changed

The guarded runner already records verified data digests. The judge and
per-item writer now retain the four train/dev digests, label-checker and
record-parser digests, card hash, actual score-run ID, and an ordered score
vector content hash. No test-split digest or item is copied into the
scope. Failed pre-score candidate attempts carry an explicitly separate
intended checkout scope; missing/malformed guarded evidence is not scored.
A proposal name or original prompt is not score-run provenance.

The selector compares only the current proven cohort and its compatible
families; the historical board still displays legacy statistics identified
as unverified and separates scoped front comparisons. The store keeps
legacy records; scoped queries reject mismatched item vectors, raw scope
metadata or duplicate run/part keys and use only current compatible data.
The current allocator replay is a distinct system-map/loop-health record
from the historical S1-01 board; neither is a live dispatch observation.
The newly merged history-prompt path also checks the same identity both
when building a summary and when reading cached text. Unscoped cached
history cannot enter the new prompt. The proposed assignment policy name
is distinct from the already registered 2026-12-25 history trial; the old
rule and its records are unchanged. Do not activate this draft mid-trial.
The existing historical audit uses its own board record, not allocation.

Source-checked parser equivalence: run 44486290814 head
`8f46c378151ce1317e52261cd02efc00834f3aac`, historical
`runner/records.py` SHA256
`a8f6886b193e673aa035de6496b222a7f8717dd0fdc12c35ede563abbdf68089`.
Main SHA256
`c998fc703cbcb1c84311a0a32777fe45df5cf4bb3d39e427a3e883ac9ce92f44`.
The old file is a byte-for-byte prefix of the newer one; the sole added
function is clustered_se, not called by the label checker. Raw digests
are kept; only this verified exact pair shares a comparison ID. All nine
guarded adult/optdigits/text reference tables remain usable. The text bar
now uses the actual digest-matching dev JSON, 81,784.84 Ir/item, instead
of the previously fixed 80,395.6.

Anomaly already has guarded current-data evidence in
`runner/results/2026-12-24-no-model-search/dev.json`. The previous
filename-based reference discovery missed it. The 3 measured label
families now become references directly; only 3 still-unmeasured families
are included in the extra candidate list (the mandatory linear and floor
are unchanged). The search-* alternatives are *not* silently admitted
as proposer families: that trial's cross-task adoption rule stays intact.
The store now checks and decodes all eight packed candidates, 16,000 item
scores on 2,000 dev windows. Actual scoped query shows search-2300 .991
best single and .993 any-candidate oracle; the oracle is only a ceiling.
No new score was produced.

## Historical reconstruction, not a production migration

`audit.json` is a read-only replay over 9,254 historical records.
2,069 have per-item records, 78 name a different actual scoring run, and
1,190 distinct score runs occur there. 29 older anomaly prompt cards
were scored with the current linear reference. All 29 had actual scoring
run IDs. For this targeted sample, public run metadata identifies 15
successful first-attempt score runs on main at three exact source pins:
6e8ca62eec61f30dd9e87c92abc1bf6336f28be0,
d8524491f51de320c309df4c26a3e78d816429f8,
ddd12a8fbb1fe6ef724a169b26d63785baa38bf4.
Their identical scoring workflow checks out the run's head, builds the
named data and scores it after runner/task() verifies the card hashes.
The four actual checkout data digests, checker and parser agree with the
current anomaly cohort. The per-item candidate, run, mean, SE, cost and
vector length/mean agree with the archived summary. These are reconstructed
source-provenance records, not retained raw evaluate digests. No historical
files have been rewritten or automatically admitted as verified.

Strict allocation over the untagged archive alone would cold-start all
four arms: adult 1,690, anomaly 1,097, digits 1,749, text 1,683 answered/
scored attempts omitted from comparison; 0 verified historical attempts
are currently stamped. In the targeted reconstruction alone, anomaly has
29 compatible attempts and 5 reward hits. This is not enough to activate
strict allocation. **Hold the allocator change in draft until historical
reconstruction is expanded or a deliberately bounded migration is
approved.** Do not discard history or infer score provenance from a
proposal ID or a reference accuracy. The existing guarded CI and
read-only source checks can settle this without paid model calls.

Reproduce locally with the pinned archive tarball, the recorded metadata
(from this audit), and exact scoring-checkout source files:

```sh
curl -fL https://codeload.github.com/5kasgard/exagium/tar.gz/f36ce9b4abd70b47ad1dc98ead4a10c3d14b00f6 -o /tmp/proposals.tar.gz
python -c 'import json; print(json.dumps(json.load(open("experiments/proposal_scope_repair/audit.json"))["score_run_metadata"]))' >/tmp/scope-run-metadata.json
# For each head in audit.json source_pins, fetch the five source_paths
# in replay.py from raw.githubusercontent.com/5kasgard/exagium/HEAD/FILE
# into /tmp/scope-score-sources/HEAD/FILE. Verify SHA256 in audit.json.
python experiments/proposal_scope_repair/replay.py /tmp/proposals.tar.gz /tmp/scope-run-metadata.json /tmp/scope-score-sources /tmp/scope-audit.json
```

Separate reviewer reproduced duplicate false oracle, rejected wrong-vector
pairing, verified exact parser compatibility, current anomaly refs and
packed score ingestion, and identified the historical-board/live-map
consumer distinction and rollout cold-start. Findings addressed; migration
is deliberately not activated. Tests: proposal, store and experiments
suites (see PR checks). Existing source record preserved; no new model
or test score in this change.
