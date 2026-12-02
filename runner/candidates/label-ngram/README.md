# label-ngram: the P5 proposal prop-46084072558-2, unchanged (model-written)

`train.py` and `infer.c` are byte-identical to what `runner/proposals/extract.py` takes from
`proposals/prop-46084072558-2/reply.md` at proposals commit d98de1e9b52e5e80662c61cfa435f3e8aa8299b2 (sha256 90ff792c…
and 2515f3df…, the digests P5c's confirm run recorded). An interpolated n-gram character model with additive smoothing,
order 3-5 and alpha chosen on the last 20% of train. Confirmed above every family on a held-out 20% of train
(`runner/results/2026-12-02-p5c/`); promoted here for the test-gated run P5d (`runner/proposals/confirm/PLAN-P5d.md`).
