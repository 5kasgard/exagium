"""P34: minif2f_lean_check2 again, after the checker bug it found was fixed; same rule."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minif2f_lean_check2 as K  # noqa: E402

PLAN = ("Why again: minif2f_lean_check2 (rule fixed in its commit before the run) failed in run 46998666996 because the "
        "hardened check.py had lost its records() reader in the rewrite: run.py's checker call crashed (NameError), "
        "while all nine controls, which call score() directly, were right (shipped proofs 1 through the new --json path; "
        "sorry, native_decide, axiom, #exit and the three spoofs 0). That record stands. records() is restored and a "
        "unit test now drives main()'s plumbing (it fails on the broken file). Method and rule are check2's, unchanged: "
        + K.PLAN.split("Method: ")[1])

SPOOF, run, rule = K.SPOOF, K.run, K.rule
