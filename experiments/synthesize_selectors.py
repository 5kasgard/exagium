"""Generate executable, budget-constrained selectors without a model call (P11/P12/P19 follow-up)."""
import base64
import itertools
import json
import math
import random
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = {
    "adult-dev": ("runner/results/2026-11-20-p5a/dev-adult.json", "adult", 6513, "44626963486"),
    "text-dev": ("runner/results/2026-11-20-p5a/dev-text.json", "text", 6000, "44626963486"),
    "digits-confirm": ("runner/results/2026-12-02-p5c/confirm-optdigits.json", "optdigits-confirm", 573, "46792204554"),
    "text-confirm": ("runner/results/2026-12-02-p5c/confirm-text.json", "text-confirm", 4800, "46792188966"),
}
PLAN = """Can a finite program synthesizer turn existing complementary parts into a useful capability without an LLM?
Earlier experiments complement, complement_samme and route_select tested particular votes or nearest-neighbour
selectors; compose/ makes chosen cascades. Here enumerate every ordered pair of scored single-byte classifier parts,
including measured below-floor parts, and generate two conditional programs: a label-gated cascade (run the secondary
only if the primary output is a learned gate key), and a pair-output lookup (always run both; choose secondary on a
learned ordered output pair). Singles are also candidates. No item ID or correctness is an input at execution.
Fit keys on four folds only: net secondary wins >= max(2, ceil(2*sqrt(discordant count))); a conservative heuristic,
not a significance test. Five folds, shuffled with seed 0; fit and select inside each training fold, then replay on
the untouched fold. Select quality by maximum correct within the training-best single's component Ir budget; economy
by minimum component Ir within 0.005 training accuracy of that single. Deterministic ties: cost, accuracy, single
before composition, name. Cost proxy = saved per-part mean Ir/item times the observed invocation share; excludes
selector, startup, data movement, and interactions, and uses historical whole-split part costs. It is NOT a new
measured instruction count or a hardware routing decision. The four historical files in SETS are reused, not new data.
Primary decision: text-confirm only (the earlier confirmation split, still historically inspected and reused).
Holds if at least one fold selects a composite and either quality gains >= max(0.01, 2 paired descriptive SE)
at proxy cost <= baseline, or economy costs <= 0.75 of baseline with gain - 2 paired descriptive SE >= -0.005.
Other datasets exploratory. These effect/budget thresholds are provisional objectives fixed before replay, not
general limits. Fails otherwise. Invalid for malformed/misaligned evidence, missing cc or failed native equivalence.
For the best calibration composite in fold 0 of each set, generate C99 sparse sorted-key and dense bitset programs;
exhaustively compare their decisions to the calibrated reference over every possible input key (256 or 65536).
Record encoded table bytes and actual source SHA; do not infer speed from representation size. No model calls, no
promotion or routing; this tests generation and lowering, not a complete trained deployable system. Future work
needs fresh data and target-hardware measurement of the actual end-to-end composition."""


def load(path, task, n, run_id):
    raw = json.loads(path.read_text())
    if (raw.get("task"), raw.get("n"), str(raw.get("run_id"))) != (task, n, run_id):
        raise ValueError("wrong task, item count or run")
    parts = {}
    for name, p in sorted(raw["candidates"].items()):
        b = base64.b64decode(p["output_b64"], validate=True)
        # A record is a four-byte little-endian length followed by exactly one byte.
        if len(b) != 5 * n or any(b[i:i+4] != b"\x01\x00\x00\x00" for i in range(0, len(b), 5)):
            raise ValueError(f"{name}: not {n} single-byte records")
        out = b[4::5]
        right = tuple(i["score"] for i in p["items"])
        ir = p["ir_per_item"]
        if len(right) != n or any(x not in (0, 1) for x in right):
            raise ValueError(f"{name}: bad binary scores")
        if isinstance(ir, bool) or not isinstance(ir, (int, float)) or not math.isfinite(ir) or ir <= 0:
            raise ValueError(f"{name}: missing usable component cost")
        parts[name] = (out, right, ir)
    if not parts:
        raise ValueError("empty part set")
    # Equal outputs must carry equal scores; at most one distinct output can be correct.
    for i in range(n):
        seen = {}
        for out, right, _ in parts.values():
            if out[i] in seen and seen[out[i]] != right[i]:
                raise ValueError(f"item {i}: same output, different score")
            seen[out[i]] = right[i]
        if sum(seen.values()) > 1:
            raise ValueError(f"item {i}: multiple correct labels")
    return parts


def key(kind, a, b=0):
    return a if kind == "cascade" else (a << 8) | b


def fit(parts, primary, secondary, kind, train):
    a, ar, _ = parts[primary]
    b, br, _ = parts[secondary]
    stats = defaultdict(lambda: [0, 0])
    for i in train:
        d = br[i] - ar[i]
        if d:
            cell = stats[key(kind, a[i], b[i] if kind == "pair" else 0)]
            cell[0] += d
            cell[1] += 1
    return frozenset(k for k, (gain, discordant) in stats.items()
                     if gain >= max(2, math.ceil(2 * math.sqrt(discordant))))


def measure(parts, policy, indices):
    kind, primary, secondary, keys = policy
    a, ar, ac = parts[primary]
    if kind == "single":
        return [ar[i] for i in indices], ac * len(indices), 0
    b, br, bc = parts[secondary]
    picked = [key(kind, a[i], b[i] if kind == "pair" else 0) in keys for i in indices]
    invoked = len(indices) if kind == "pair" else sum(picked)
    return [br[i] if use else ar[i] for i, use in zip(indices, picked)], ac * len(indices) + bc * invoked, invoked


def manifest(p):
    kind, primary, secondary, keys = p
    return {"kind":kind, "primary":primary, "secondary":secondary, "keys":sorted(keys)}


def candidates(parts, train):
    for a in parts:
        yield ("single", a, "", frozenset())
    for a, b in itertools.permutations(parts, 2):
        for kind in ("cascade", "pair"):
            keys = fit(parts, a, b, kind, train)
            if keys:
                yield (kind, a, b, keys)


def rank_quality(row):
    p, correct, cost = row
    return (-correct, cost, p[0] != "single", p[:3])


def rank_economy(row):
    p, correct, cost = row
    return (cost, -correct, p[0] != "single", p[:3])


def select(parts, train):
    rows = []
    for p in candidates(parts, train):
        scores, cost, _ = measure(parts, p, train)
        rows.append((p, sum(scores), cost / len(train)))
    baseline = min((r for r in rows if r[0][0] == "single"), key=rank_quality)
    quality = min((r for r in rows if r[2] <= baseline[2]), key=rank_quality)
    economy = min((r for r in rows if r[1] >= baseline[1] - 0.005 * len(train)), key=rank_economy)
    composite = min((r for r in rows if r[0][0] != "single"), key=rank_quality, default=None)
    return baseline[0], quality[0], economy[0], composite[0] if composite else None, {
        k:sum(r[0][0] == k for r in rows) for k in ("single", "cascade", "pair")
    }


def emit_c(kind, keys, representation):
    """C99 membership program. The only runtime input is the observed output key."""
    if kind not in ("cascade", "pair"):
        raise ValueError("not a composite")
    n = 256 if kind == "cascade" else 65536
    keys = sorted(set(keys))
    if any(type(k) is not int or not 0 <= k < n for k in keys):
        raise ValueError("key outside declared domain")
    head = "#include <stdint.h>\n#include <stdio.h>\n"
    if representation == "dense":
        mask = bytearray(n // 8)
        for k in keys:
            mask[k // 8] |= 1 << (k % 8)
        data = ",".join(f"[{i}]={v}" for i,v in enumerate(mask) if v) or "0"
        body = f"static const unsigned char mask[{len(mask)}]={{{data}}};\nstatic int use(unsigned k){{return (mask[k>>3]>>(k&7))&1;}}\n"
        size = len(mask)
    elif representation == "sparse":
        data = ",".join(map(str, keys)) or "0"
        body = f"static const uint16_t keys[{max(1,len(keys))}]={{{data}}};\nstatic int use(unsigned k){{unsigned lo=0,hi={len(keys)};while(lo<hi){{unsigned m=lo+(hi-lo)/2;if(keys[m]<k)lo=m+1;else hi=m;}}return lo<{len(keys)}&&keys[lo]==k;}}\n"
        size = 2 * max(1, len(keys))
    else:
        raise ValueError("unknown representation")
    # Harness enumerates the declared inputs. This measures equivalence, not runtime performance.
    return head+body+f"int main(void){{for(unsigned k=0;k<{n};++k)if(putchar(use(k))==EOF)return 1;return 0;}}\n", size


def verify_native(policy):
    import hashlib
    kind, _, _, keys = policy
    n = 256 if kind == "cascade" else 65536
    expected = bytes(k in keys for k in range(n))
    cc = shutil.which("cc")
    if cc is None:
        raise ValueError("cc unavailable")
    result = {}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for rep in ("sparse", "dense"):
            src, size = emit_c(kind, keys, rep)
            (d/"selector.c").write_text(src)
            subprocess.run([cc, "-std=c99", "-O2", str(d/"selector.c"), "-o", str(d/"selector")],
                           check=True, capture_output=True)
            observed = subprocess.run([str(d/"selector")], check=True, capture_output=True).stdout
            if observed != expected:
                raise ValueError(f"{rep}: C output differs from reference")
            result[rep] = {"table_bytes":size, "source_sha256":hashlib.sha256(src.encode()).hexdigest(),
                           "checked_inputs":n}
    return result


def evaluate(parts, n):
    order = list(range(n))
    random.Random(0).shuffle(order)
    folds = [order[k::5] for k in range(5)]
    history = []
    totals = {k:{"correct":0, "cost":0, "delta":[], "composite_folds":0}
              for k in ("baseline", "quality", "economy")}
    native = None
    for k, test in enumerate(folds):
        train = [i for j,f in enumerate(folds) if j != k for i in f]
        base, quality, economy, composite, counts = select(parts, train)
        if k == 0 and composite:
            native = {"policy":manifest(composite), "representations":verify_native(composite)}
        baseline_scores, _, _ = measure(parts, base, test)
        fold = {"n":len(test), "generated":counts, "policies":{}}
        for name,p in (("baseline",base),("quality",quality),("economy",economy)):
            scores, cost, invoked = measure(parts,p,test)
            t = totals[name]
            t["correct"] += sum(scores)
            t["cost"] += cost
            t["delta"].extend(a-b for a,b in zip(scores,baseline_scores))
            t["composite_folds"] += p[0] != "single"
            fold["policies"][name] = dict(manifest(p), correct=sum(scores), cost_proxy=cost/len(test),
                                           secondary_invoked=invoked)
        history.append(fold)
    summary = {}
    for name,t in totals.items():
        mean = sum(t["delta"]) / n
        se = math.sqrt(sum((d-mean)**2 for d in t["delta"]) / (n-1) / n)
        summary[name] = {"accuracy":t["correct"]/n, "cost_proxy":t["cost"]/n,
                         "cost_ratio":t["cost"]/totals["baseline"]["cost"], "gain":mean, "paired_se":se,
                         "composite_folds":t["composite_folds"]}
    return {"n":n,"n_parts":len(parts),"folds":history,"summary":summary,"native":native}


def run():
    result = {}
    for name,(path,task,n,run_id) in SETS.items():
        try:
            result[name]=evaluate(load(ROOT/path, task, n, run_id),n)
        except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as e:
            result[name]={"error":f"{type(e).__name__}: {e}"}
    return result


def rule(result):
    bad = [k for k in SETS if k not in result or "error" in result[k]]
    if bad:
        return {"verdict":"invalid","why":f"missing or invalid data / native verification: {bad}"}
    q,e = (result["text-confirm"]["summary"][k] for k in ("quality","economy"))
    quality = q["composite_folds"] > 0 and q["gain"] >= max(.01,2*q["paired_se"]) and q["cost_ratio"] <= 1
    economy = e["composite_folds"] > 0 and e["gain"]-2*e["paired_se"] >= -.005 and e["cost_ratio"] <= .75
    return {"verdict":"holds" if quality or economy else "fails",
            "why":f"text-confirm: quality={quality}, economy={economy}; cost is component Ir proxy only"}
