"""Input for the prover_timing job: a fixed sample of miniF2F dev statements (every 50th, first 5) at the pinned commit.

    python3 -I kaggle/jobs/prover_timing/prepare.py OUT.json [MAX_NEW_TOKENS]

MAX_NEW_TOKENS defaults to 8192: a cap for this timing run (5 attempts must fit one session), a quarter of the model
card's 32K per attempt; timing.json's hit_cap counts attempts the cap cut short, so the cost of full-length attempts
can be extrapolated from tokens/s.
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tasks", "minif2f_lean"))
import lean_source as L  # noqa: E402

out, cap = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8192
L.checkout()
st = L.statements(os.path.join(L.PROJECT, L.SPLITS["dev"]))
pick = [(n, t) for n, t, _ in st[::50][:5]]
json.dump({"statements": pick, "max_new_tokens": cap, "source": f"{L.MINIF2F[0]}@{L.MINIF2F[1]} dev, every 50th"},
          open(out, "w"), indent=1)
print(f"{len(pick)} of {len(st)} dev statements: {[n for n, _ in pick]}")
