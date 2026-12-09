"""Input for the prover_batch job (P34): does vLLM's aggregate throughput on Kaggle's T4 x2 reach the ~90 tokens/s
P34 needs once the batch is large? Same script as prover_timing (script.py is a link to it), different input:

    python3 -I kaggle/jobs/prover_batch/prepare.py OUT.json

Run 48263621712 measured 33.7 tok/s on a batch of 5 at an 8,192-token cap, tail-bound: one request ran to the cap
alone after the others stopped. Here: 32 dev statements (every 8th), sized so the batch still fits the vLLM timeout if
batching gains nothing: 32 x 4,624 tokens (that run's mean, 5 samples) / 33.7 tok/s = 4,391 s plus ~260 s install and
load. The timeout is 7,500 s (no baseline runs after vLLM here, so it takes the job's whole budget inside lane.py's
8,400 s poll): it holds even at a 6,200-token mean (review of PR #445: 5 samples make the mean uncertain, and the vLLM
worker saves only at the end, so an overrun loses everything). 48 statements would need ~6,590 s at the old mean. Same cap and sampling, vLLM still eager (one variable
changed: batch size), and no transformers baseline (measured already; it is what overran the 8,400 s poll).
Decision rule, fixed before the run: holds if batched_tokens_per_s >= 90; fails if under 90; invalid if vLLM errored.
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tasks", "minif2f_lean"))
import lean_source as L  # noqa: E402

N, STEP, CAP = 32, 8, 8192
out = sys.argv[1]
L.checkout()
st = L.statements(os.path.join(L.PROJECT, L.SPLITS["dev"]))
pick = [(n, t) for n, t, _ in st[::STEP][:N]]
json.dump({"statements": pick, "max_new_tokens": CAP, "transformers_n": 0, "vllm_timeout": 7500, "budget_s": 7500,
           "source": f"{L.MINIF2F[0]}@{L.MINIF2F[1]} dev, every {STEP}th, first {N}",
           "rule": "holds if vllm.batched_tokens_per_s >= 90 (P34), fails if under, invalid if vLLM errored"},
          open(out, "w"), indent=1)
print(f"{len(pick)} of {len(st)} dev statements")
