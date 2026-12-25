"""Each planted fault must make transfer/test_fetch.py fail. Run on a copy."""
import os, shutil, subprocess, sys, tempfile
SRC, PY = "/home/claude/forge/wt/q54m/transfer", "/home/claude/forge/venvs/npvenv/bin/python"
M = [
 ("default class loses D too", "families.py", "G[c] = W.T @ W - lost - (D if c != default else 0)", "G[c] = W.T @ W - lost - D"),
 ("rows of higher rules not lost", "families.py", "            lost = lost + S.T @ S\n", "            pass\n"),
 ("one-bit rules only", "families.py", "twice = np.tri(nb, nb, -1, dtype=bool)", "twice = ~np.eye(nb, dtype=bool)"),
 ("no bits: error", "families.py", "    if not bits:\n        return dict(bits=bits, rules=rules, C=C, default=default)\n", ""),
 ("C: no cut-off check", "infer_cp.c", 'if (end - p < 2) bad("cut off");', ""),
 ("C: no length check", "infer_cp.c", 'if (end - p < 2 + len) bad("cut off");', ""),
 ("C: atom above the bits", "infer_cp.c", "if (a < 0 || a >= nb)", "if (a < 0)"),
 ("C: second bit ignored", "infer_cp.c", " && (uint8_t)(xi[r->j[1]] - r->lo[1]) <= r->span[1]", ""),
 ("C: not the lowest class", "infer_cp.c", "for (long c = 0; c < C; c++)", "for (long c = C - 1; c >= 0; c--)"),
 ("decide: optdigits not needed", "decide_cp.py", 'for t in ("optdigits",) + NON_DIGIT)', "for t in NON_DIGIT)"),
 ("decide: dear baseline is enough", "decide_cp.py", "cheap = min((b for b in BASE if not (behind(b, best) and behind(b, f))), key=lambda b: s[b][\"ir\"])", "cheap = best"),
 ("decide: any baseline's cost", "decide_cp.py", "if not (behind(b, best) and behind(b, f))", "if True"),
 ("decide: level with the better one only (review 2)", "decide_cp.py", "if not (behind(b, best) and behind(b, f))", "if not behind(b, best)"),
 ("decide: level with the family only", "decide_cp.py", "if not (behind(b, best) and behind(b, f))", "if not behind(b, f)"),
 ("decide: no error bar", "decide_cp.py", "matched, cheaper = diff >= -2 * se", "matched, cheaper = diff >= 0"),
 ("decide: 10% forgotten", "decide_cp.py", 's[f]["ir"] * 1.10 <', 's[f]["ir"] <'),
]
bad = 0
for name, f, a, b in M:
    with tempfile.TemporaryDirectory() as t:
        shutil.copytree(SRC, t + "/transfer"); p = f"{t}/transfer/{f}"; s = open(p).read(); assert s.count(a) == 1, (name, s.count(a))
        open(p, "w").write(s.replace(a, b))
        r = subprocess.run([PY, "-B", "test_fetch.py"], cwd=t + "/transfer", capture_output=True, text=True, timeout=300)
        caught = r.returncode != 0; bad += not caught; print("caught  " if caught else "SURVIVED", name)
print("survivors:", bad)
