# Selector synthesis pilot: joint behaviour and machine-generated mechanisms

Recorded by ChatGPT, 2026-12-23. Follow-up to P11/P12/P19 and prior experiments `complement.py`,
`complement_samme.py`, `route_select.py`; not a new queue item. Owner's stated direction: generate
capabilities and their computational mechanisms, then compose and measure the resulting object;
component strengths and weaknesses alone may not predict the composite.

## Measured (local, historical replay, not fresh data)

Rule and source pinned before replay at `116434fd5d154fe2e47955e644acdff3661a1686`;
base main `85a6681ee804f797b92d96dfc3d7c4a53d46c5c3`.
The four source Git blobs were read via the GitHub connector at that main ref. For local transfer only,
the consumed fields (task, n, run_id, all candidate output_b64, binary items.score and ir_per_item) were
losslessly projected; unrelated fields were omitted. Exact source blobs:

- adult: `ff398e7e99dce32b395544e180cdafdceeab517c`
- text dev: `528ce7a17e9ada9173f267c5859a9b74b984f08a`
- digits confirmation: `7b270ff5187decea35916307c089e395ab107528`
- text confirmation: `5a8d9939750f89c5f0df31dd56cabaced3d4cbfb`

Full fold records and exact selected keys, source hashes and platform are in
`selector-synthesis-replay.json`. Six local unit tests pass (the same-marginals fixture strengthened after replay
to hold the truth labels fixed; the experiment and decision rule are unchanged). Mechanisms are generated in
approximately 5.9 seconds on the local CPU including compilation and exhaustive native checks. This is one host,
one measurement, not a provider benchmark. No model or paid calls. Local command from repo root:

    python3 -m unittest discover -s experiments -p test_synthesize_selectors.py -q
    python3 -I experiments/run_one.py synthesize_selectors /tmp/synthesis-record

The latter uses the repository's normal verdict artifact convention. The saved local result here came from
calling run() and rule() directly on the two source-identical scripts and projected data, not a CI workflow;
no queue or experiment ledger mutation.

| Dataset | Items | Nonempty composite hypotheses across folds | Best single accuracy | Economy accuracy | Economy component Ir ratio |
|---|---:|---:|---:|---:|---:|
| Adult dev | 6513 | 176 | 0.866421 | 0.861968 | 0.719706 |
| Text dev | 6000 | 300 | 0.392333 | 0.392333 | 1.000000 |
| Digits confirmation | 573 | 82 | 0.984293 | 0.977312 | 0.924969 |
| Text confirmation | 4800 | 493 | 0.537500 | 0.531875 | 0.914330 |

There are 1,051 fitted nonempty composite policy instances plus 160 single instances across 20 folds (not
1,051 distinct new capabilities). Quality chose a single in every fold. Economy selected a cascade in
two adult folds and three text-confirm folds. On adult the proxy cost savings are promising but the
accuracy loss and uncertainty preclude treating them as an equivalent win. Text confirm misses both
predeclared objectives. Verdict **fails**, not invalid. The generator worked; these particular generated
policies did not meet the objective. No pruning of the hypotheses or parts follows from this result.

The fixture holds the two parts' ground-truth labels, correctness vectors (each 50%), and cost fixed
while changing the observable outputs: one joint geometry admits 100% correct selection, the other
does not improve beyond 50% for this policy family. This is a controlled known answer, not evidence of
a universal emergence law. Marginal metrics, and even correctness-vector overlap, cannot identify
whether a selector can exploit complementary errors from observable outputs.

## Representation and mechanism

Each dataset's first fold best calibration composite was lowered to sparse C99 binary-search and
dense C99 bitset membership implementations, and both were exhaustively compared with the reference
on their full key domains (132,608 individual native decisions across the eight compilations).
For the three one-key cascade examples, table payload was 2 vs 32 bytes; for text-confirm's
two-key pair policy it was 4 vs 8,192 bytes. These are generated table payloads, not total binary
size, latency or proof that sparse is preferable for every host. Generated programs can be rebuilt
from the saved policy manifests via `emit_c`. Nothing was promoted, installed, or routed.

Component Ir sums are proxy costs only; no cost includes the selector, startup, interactions or
device transfers. Replay selects and fits on calibration folds, tests separately, but reuses data
previously seen by the project. Candidate selection and paired SE do not establish prospective
statistical validity; new held-out data and metered end-to-end executions are needed before promotion.

## Next discriminator (hypothesis, not yet run)

The simple selector search generates a new program from measured inputs, but it cannot create a
new output or a feedback-dependent state, or expose hidden intermediate representations.
Explore bounded, typed compositions where a stage can transform another stage's input and where the
result can be tested against a property neither component satisfies independently. Keep interaction
tests and context/host constraints alongside component evidence. Compare exact algebraic, table,
state-machine and learned operator families; preserve candidates and failures under original conditions,
and rank only for the current objective. Do not assume the number of possible compositions can be
searched exhaustively. A new mechanism must pay its verification, interface and execution costs;
a new search family needs an isolated known-answer fixture and a prospective test on genuinely unseen data.
