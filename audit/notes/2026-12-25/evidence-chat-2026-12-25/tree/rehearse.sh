#!/bin/bash
# Dress rehearsal of transfer.yml for PLAN.md step 3 on training rows only: 80% to learn from, 20% in the place of the eval split.
set -eu; WT=/home/claude/forge/wt/tree; PY=/home/claude/forge/venvs/npvenv/bin/python; R=/home/claude/forge/risk/tree/reh; rm -rf "$R"; mkdir -p "$R"
$PY -B - "$R" <<'P'
import json, os, sys, numpy as np
sys.path.insert(0, "/home/claude/forge/wt/tree/transfer"); import families as F
for t in ("optdigits", "text", "adult"):
    card, X, y, _ = F.load("/home/claude/forge/risk/tasks/" + t); p = np.random.default_rng(382).permutation(len(y)); cut = len(y) * 8 // 10
    a, b = np.sort(p[:cut]), np.sort(p[cut:]); d = os.path.join(sys.argv[1], t); os.makedirs(d + "/w")
    for n, v in (("train.x", X[a]), ("train.y", y[a].astype(np.uint8)), ("eval.x", X[b]), ("eval.y", y[b].astype(np.uint8))): v.tofile(os.path.join(d, n))
    json.dump(dict(card, n_train=len(a), n_eval=len(b)), open(d + "/card.json", "w"))
P
for t in optdigits adult text; do
  W=$R/$t/w; for c in table lgn cp tree; do gcc -O2 -std=c11 -ffp-contract=off -Wall "$WT/transfer/infer_$c.c" -o "$W/infer_$c"; done
  for f in linear mlp16 tree tree128; do for s in 1 2 3; do echo "$f $s"; done; done | xargs -P 2 -L 1 bash -c 'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$0" -I "$1/transfer/families.py" "$2" "$3" "$4" "$2/w/$3-s$4.bin" > "$2/w/$3-s$4.json"' "$PY" "$WT" "$R/$t"
  cat "$W"/*.json; $PY -I "$WT/transfer/own.py" "$W"; $PY -I "$WT/transfer/meter.py" "$R/$t" "$W" "$R/result-$t.json" --timing-items 6000
done
$PY -I "$WT/transfer/decide.py" "$R"/result-*.json --out "$R/decision.json" | tail -40
$PY -I "$WT/transfer/decide_cp.py" "$R"/result-*.json --family tree --out "$R/q54-tree.json"
