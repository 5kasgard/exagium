"""Each planted fault must make transfer/test_fetch.py fail. Run on a copy."""
import shutil, subprocess, tempfile
SRC, PY = "/home/claude/forge/wt/tree/transfer", "/home/claude/forge/venvs/npvenv/bin/python"
M = [
 ("no equality tests", "families.py", "((False, np.arange(d)), (True, np.flatnonzero(cat)))", "((False, np.arange(d)),)"),
 ("equality on every column", "families.py", "(True, np.flatnonzero(cat))", "(True, np.arange(d))"),
 ("gain without the parent", "families.py", " - (tot ** 2).sum() / n\n", "\n"),
 ("gain per row, not per leaf", "families.py", "            best = (float(g.flat[k]), (int(cols[j])", "            best = (float(g.flat[k] / n), (int(cols[j])"),
 ("depth first", "families.py", "heapq.heappush(heap, (-s[0], k, s[1]))", "heapq.heappush(heap, (-k, k, s[1]))"),
 ("one leaf too many", "families.py", "while heap and len(splits) + 1 < leaves:", "while heap and len(splits) < leaves:"),
 ("larger size on a tie", "families.py", "best = max(best, (now, -n))", "best = max(best, (now, n), key=lambda t: (t[0], abs(t[1])))"),
 ("size chosen on the rows it grew on", "families.py", "TREE_MAX), X[a], y[a], C, X[b], y[b])", "TREE_MAX), X[a], y[a], C, X[a], y[a])"),
 ("final tree from four fifths", "families.py", "return tree_model(tree_grow(X, y, C, cat, leaves), X, y, C)", "return tree_model(tree_grow(X[a], y[a], C, cat, leaves), X[a], y[a], C)"),
 ("seed ignored", "families.py", "p, cut = np.random.default_rng(seed)", "p, cut = np.random.default_rng(0)"),
 ("numpy: range one short", "families.py", "(v <= t[:, 1] + t[:, 2])", "(v < t[:, 1] + t[:, 2])"),
 ("C: range one short", "infer_tree.c", "- T[k].lo) > T[k].span]", "- T[k].lo) >= T[k].span]"),
 ("C: child may point back", "infer_tree.c", "c <= k || c >= n", "c >= n"),
 ("C: child may leave the array", "infer_tree.c", "c <= k || c >= n", "c <= k"),
 ("C: any class", "infer_tree.c", " : ~c >= C) bad(\"child\")", " : 0) bad(\"child\")"),
 ("C: range past 255", "infer_tree.c", "p[2] > 255 - p[1]", "p[2] > 255"),
 ("C: extra bytes", "infer_tree.c", "5 + 5 * n != nw / 4", "5 + 5 * n > nw / 4"),
 ("C: column unchecked", "infer_tree.c", "p[0] < 0 || p[0] >= d || ", ""),
 ("C: root unchecked", "infer_tree.c", 'if (n ? root != 0 : root >= 0 || ~root >= C) bad("root");', ""),
 ("C: N unchecked", "infer_tree.c", "N < 0 || N > nx / d", "N < 0"),
 ("meter: wrong program", "meter.py", '("lgn", "cp", "tree")', '("lgn", "cp")'),
 ("own tree: == as <=", "own.py", 'f"x[{j}] == {lo}" if span == 0', 'f"x[{j}] <= {lo}" if span == 0'),
 ("own tree: a range as <=", "own.py", 'f"(uint8_t)(x[{j}] - {lo}) <= {span}"', 'f"x[{j}] <= {lo + span}"'),
 ("own table: padding can win", "own_table.c", ": H ? 0.0f : -INFINITY;", ": 0.0f;"),
 ("own table: padding can win behind a hidden layer", "own_table.c", "k < OUT ? row(b2, k) : -INFINITY;", "k < OUT ? row(b2, k) : 0.0f;"),
 ("own table: classes swapped", "own_table.c", "t[1] - t[0]", "t[0] - t[1]"),
 ("own table: no rectifier", "own_table.c", "a[k] = _mm256_max_ps(a[k], _mm256_setzero_ps());", ";"),
 ("own: the trees are left out", "own.py", 'fam.startswith(("mlp", "tree"))', 'fam.startswith("mlp")'),
 ("decide: generic programs are enough", "decide_cp.py", 'leads=x["leads"] and own[f]["leads"]) for', 'leads=x["leads"]) for'),
 ("decide: own programs are enough", "decide_cp.py", 'leads=x["leads"] and own[f]["leads"]) for', 'leads=own[f]["leads"]) for'),
 ("decide: the fixed size decides", "decide_cp.py", '"tree": ("tree", "tree128")', '"tree": ("tree128", "tree")'),
]
import sys
bad = 0
for name, f, a, b in [m for m in M if not sys.argv[1:] or any(w in m[0] for w in sys.argv[1:])]:
    with tempfile.TemporaryDirectory() as t:
        shutil.copytree(SRC, t + "/transfer", ignore=shutil.ignore_patterns("results")); p = f"{t}/transfer/{f}"; s = open(p).read(); assert s.count(a) == 1, (name, s.count(a))
        open(p, "w").write(s.replace(a, b))
        try: caught = subprocess.run([PY, "-B", "test_fetch.py"], cwd=t + "/transfer", capture_output=True, text=True, timeout=60).returncode != 0
        except subprocess.TimeoutExpired: caught = True
        bad += not caught; print("caught  " if caught else "SURVIVED", name, flush=True)
print("survivors:", bad)
