"""Does showing the proposer what its earlier proposals found make its next ones better? (2026-12-22)"""
import json, math, os, re, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = ("A coin per proposal (runner/proposals/propose.py --history) shows the task's record to half of the proposals (arm "
        "history) and withholds it from the other half (arm control). Cohort: the first 1,600 proposals assigned to each arm, in "
        "the order their results reached the proposals branch (then by run), each with its result as first recorded on the proposals branch (a later rescore never "
        "changes it). Measure: the normalised gain per assigned proposal, 0 if the program did not run, did not beat the "
        "floor or was not scored (no reply, an outage, a lost score), else its accuracy above the floor over BEST above the "
        "floor (BEST: each task's best accuracy on 2026-12-21, before the first toss). The difference history - control is "
        "taken per task and weighted by the task's share of the cohort. A task counts only with at least 30 proposals in "
        "each arm. Rule: invalid under 1,600 assigned in either arm, under 640 scored in either arm, or if the counted tasks "
        "hold under 90% of the cohort; holds if the difference is at least 2 standard errors above 0 (the larger of the "
        "standard error with proposals taken as independent and with batches as the units); fails otherwise. "
        "Reported beside it, never deciding: the gain among scored proposals only, the not-scored and repaired counts per arm, "
        "and from 2026-12-25 what each arm spent: model calls (the second model's included), the gain per call, model seconds, "
        "repair CPU seconds, slots lost before their call, and which model answered. Every slot's task and arm are written "
        "before the batch's first call (manifest.jsonl), so a batch that stops part way still records the slots it lost.")
BEST = {"adult": 0.8680, "text": 0.4998, "optdigits": 0.9906, "anomaly": 0.9770}   # proposals branch f45668ee
# per arm: the difference then has a standard error of 0.018 (SD within a task 0.357 over the 5,655 answered so far), so a true
# gain of 0.05 (on a mean of 0.43) is found 4 times in 5. About 10 days at the 158 answered a day of 2026-12-05..18
NEED = 800
SCORED = 600      # amendment 2026-12-23 (GPT review), before the first toss: a cohort mostly lost to outages decides nothing
# amendment 2026-12-25 (GPT review #237), before the first toss, sized from what a proposal got since the second model came
# (#758, 2026-12-24 01:39Z to 12-25 00:00Z: 186 assigned in 62 batches, 108 scored = 58%; gain per assigned proposal SD 0.337,
# within-batch correlation 0.19 for the gain and 0.45 for being scored). At 1,600 a arm the smallest difference found 4 times
# in 5 is 0.035 per assigned proposal (0.061 among scored ones), about 17 days at 186 a day; at 800 it was 0.050. The floor of
# 640 scored (40%) sits below the 1% quantile of the coverage those batches give at this size (55%): an outage like
# 2026-12-19..21 makes the trial invalid, ordinary failures do not
NEED = 1600
SCORED = 640
POLICY = "history-trial 2026-12-25"   # runner/proposals/propose.py writes it into each slot's assignment; others are not counted
# amendment 2026-12-25, later (GPT review #248), before the first toss: the slots the ledger reserved for the cohort's batches are
# the denominator. A reserved slot with no record is unknown. Invalid under 98% of reserved slots recorded (1,103 batches,
# 3,309 slots reserved 2026-12-15..25: all recorded); and "holds" needs the worst case for the unknown ones (history 0, control
# the best gain seen) to clear 2 standard errors too
COMPLETE = 0.98
PER_TASK = 30     # a task is compared only with this many proposals in each arm
SUPPORT = 0.9     # and the compared tasks must hold this share of the cohort, or the result is invalid


def git(*a, data=None):
    return subprocess.run(["git", "-C", ROOT, *a], input=data, capture_output=True, check=True).stdout


def records(ref="origin/proposals"):
    """Every result.json on the branch that names an arm of this test, as it was first committed: the record job adds it
    once, and a rescore that rewrites it later cannot change a cohort already counted (GPT review of #699, 2026-12-23).
    Fails closed (RuntimeError) where "first committed" cannot be known: a shallow clone, whose oldest commit seems to add
    every file, or a result.json whose adding commit the log does not show (a merge) or whose content is missing."""
    if git("rev-parse", "--is-shallow-repository").decode().strip() == "true":
        raise RuntimeError("shallow clone: the first version of each result is not known (fetch the full proposals history)")
    log, first, commit, order, seq = git("log", "--reverse", "--no-renames", "--diff-filter=A", "--format=@%H", "--name-only", ref, "--", "proposals/").decode(), {}, None, {}, -1
    for line in log.splitlines():
        if line.startswith("@"):
            commit, seq = line[1:], seq + 1
        elif line.endswith("/result.json") and line not in first:
            first[line], order[line] = commit, seq
    now = [n for n in git("ls-tree", "-r", "--name-only", ref, "proposals/").decode().split() if n.endswith("/result.json")]
    lost = [n for n in now if n not in first]
    if lost:
        raise RuntimeError(f"{len(lost)} results with no commit that adds them, e.g. {lost[0]}")
    names = sorted(first)
    at = iter(order[n] for n in names)
    raw, out, i = git("cat-file", "--batch", data="".join(f"{first[n]}:{n}\n" for n in names).encode()), [], 0
    while i < len(raw):
        nl = raw.index(b"\n", i)
        head = raw[i:nl].split()
        if head[-1] == b"missing":
            raise RuntimeError(f"missing object: {head[0].decode(errors='replace')}")
        size = int(head[2])
        body, i, k = raw[nl + 1:nl + 1 + size], nl + 2 + size, next(at)
        if re.search(rb'"arm":\s*"(history|control)"', body) or (POLICY and POLICY.encode() in body):   # a baseline slot of a trial batch counts as recorded
            out.append(dict(json.loads(body), _recorded=k))   # the order it reached the branch: a late result joins at the end
    return out


def gain(r):
    if not r.get("valid"):
        return 0.0
    return r["over_floor"] / (BEST[r["task"]] - (r["mean"] - r["over_floor"]))


def run(rs=None, ref="origin/proposals", lost_in=(0, 0), ledger="origin/worker-runs", reserved_in=None, other_in=()):
    read = rs is None   # from the branch: its lost.jsonl and the ledger's reservations too
    try:
        rs = records(ref) if read else rs
        res = reservations(ledger) if read else reserved_in
        lb = lost(ref) if read else list(lost_in)
        other = recorded_runs(ref) if read else set(other_in)   # every batch on the branch; those with a slot of POLICY are removed below
    except subprocess.CalledProcessError as e:
        return {"error": f"proposals branch or ledger not readable: {e.stderr.decode(errors='replace')[-200:]}"}
    except RuntimeError as e:
        return {"error": f"proposals branch not usable for a fixed cohort: {e}"}
    out, taken, cost = {}, {"history": 0, "control": 0}, {}
    # in the order the results reached the branch, then by run and proposal number (prop-<run>-<k>): a result recorded late
    # (a record push redone later) joins the cohort at the end and cannot displace one already counted
    for r in sorted(rs, key=lambda r: [r.get("_recorded", 0)] + [int(x) for x in re.findall(r"\d+", r.get("name", ""))]):
        if r.get("arm") not in taken or taken[r["arm"]] >= NEED or (r.get("assignment") or {}).get("policy") != POLICY:
            continue   # a slot assigned under another rule (another branch's propose.py, an earlier test) is not this trial
        taken[r["arm"]] += 1   # assigned: counted whether or not it was answered or scored
        a = out.setdefault(r.get("task") or "?", {}).setdefault(r["arm"], {"gains": [], "runs": [], "scored": 0, "valid": 0, "crashed": 0, "new_best": 0, "repaired": 0})
        scored = r.get("extract") != "not scored" and r.get("task") in BEST
        g = gain(r) if scored else 0.0
        a["gains"].append(g)
        a["runs"].append(batch(r))
        c = cost.setdefault(r["arm"], {"attempts": 0, "known": 0, "latency_s": 0.0, "repair_cpu_s": 0.0, "lost": 0, "answered_by": {}, "last_tried": {}})
        if "attempts" in r:   # recorded since 2026-12-25: every call this proposal made, the second model's included
            c["known"] += 1
            c["gain"] = c.get("gain", 0.0) + g
            c["attempts"] += r.get("n_attempts", len(r["attempts"]))
            c["latency_s"] += sum(x.get("latency_s") or 0 for x in r["attempts"])
            by = next((x.get("model") for x in r["attempts"] if x.get("status") == 200), None)
            c["answered_by"][by or "none"] = c["answered_by"].get(by or "none", 0) + 1
        c["last_tried"][r.get("model") or "?"] = c["last_tried"].get(r.get("model") or "?", 0) + 1
        c["repair_cpu_s"] += (r.get("repair_cost") or {}).get("cpu_s") or 0
        c["lost"] += (r.get("not_scored_why") or "").startswith("no reply recorded")
        a["scored"] += scored
        a["valid"] += bool(r.get("valid"))
        a["crashed"] += bool(r.get("extracted")) and not r.get("valid") and r.get("mean") is None
        a["new_best"] += bool(r.get("valid")) and r.get("task") in BEST and r["mean"] > BEST[r["task"]]
        a["repaired"] += bool(r.get("fixes"))
    return {"tasks": out, "cost": cost, "lost_batches": lb, "coverage": coverage(rs, out, res, lb, other)}


def recorded_runs(ref="origin/proposals"):
    """Run ids of every batch with a folder on the branch (prop-<run>-<k>)."""
    names = git("ls-tree", "--name-only", ref, "proposals/").decode().split()
    return {m.group(1) for m in (re.match(r"proposals/prop-(\d+)-\d+$", n) for n in names) if m}


def coverage(rs, out, res, lb, other=()):
    """{recorded, unknown, reserved, disagree} slots over the batches from the cohort's first to its last. With the ledger
    (res: run -> slots reserved), a reserved slot with no record of this policy is unknown, whatever the proposals branch says
    about it; a batch recorded under another policy (other: run ids, a dispatch from another branch) is not this trial's. A
    batch of this policy the ledger has no reservation for, or more recorded slots than reserved, is a disagreement: the
    denominator is then not known (a ledger rebuilt, compacted or reworded). Without the ledger (a synthetic test), the slots
    of lost.jsonl are the unknown ones."""
    runs = [int(b) for x in out.values() for a in x.values() for b in a["runs"] if str(b).isdigit()]
    if res is None or not runs:
        n = sum(len(a["gains"]) for x in out.values() for a in x.values())
        return {"recorded": n, "unknown": int(lb[0]), "reserved": None}
    lo, hi = min(runs), max(runs)
    got = {}
    for r in rs:
        b = batch(r)
        if (r.get("assignment") or {}).get("policy") == POLICY and str(b).isdigit() and lo <= int(b) <= hi:
            got[int(b)] = got.get(int(b), 0) + 1
    skip = {int(x) for x in other if str(x).isdigit()} - set(got)
    want = {int(k): v for k, v in res.items() if lo <= int(k) <= hi and int(k) not in skip}
    unknown = sum(max(0, v - got.get(k, 0)) for k, v in want.items())
    disagree = sorted(k for k, v in got.items() if v > want.get(k, 0))
    return {"recorded": sum(got.values()), "unknown": max(unknown, int(lb[0])), "reserved": sum(want.values()), "disagree": disagree}


def reservations(ref="origin/worker-runs"):
    """run id -> proposal slots the ledger reserved for it ("ledger: propose-<run> reserves nvidia:N,..."), from the ledger's
    own history, which the proposals branch cannot rewrite. Raises if the branch is not there: the denominator is not known."""
    out = {}
    for line in git("log", "--format=%s", ref).decode().splitlines():
        m = re.match(r"ledger: propose-(\d+) reserves (\S+)", line)
        n = re.search(r"(?:^|,)nvidia:(\d+)", m.group(2)) if m else None
        if n:
            out[m.group(1)] = max(out.get(m.group(1), 0), int(n.group(1)))
    return out


def lost(ref="origin/proposals"):
    """[slots, batches] of batches whose replies and manifest never reached the record job (proposals/lost.jsonl). A line that
    cannot be read raises: an unreadable count of lost slots is not zero."""
    try:
        text = git("show", f"{ref}:proposals/lost.jsonl").decode()
    except subprocess.CalledProcessError:
        return [0, 0]   # no file: no batch was lost that way
    try:
        rows = [json.loads(x) for x in text.splitlines() if x.strip()]
        rows = [r for r in rows if r.get("policy") == POLICY]   # batches dispatched under this trial's rule
        return [sum(int(r["n"]) for r in rows), len(rows)]
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise RuntimeError(f"proposals/lost.jsonl unreadable ({e}): lost slots unknown")


def batch(r):
    """The batch a proposal ran in (prop-<run>-<k>): its slots share a time, an outage and a model order, so they are not
    independent (measured 2026-12-25: correlation 0.19 for the gain within a batch)."""
    m = re.match(r"prop-(.+)-\d+$", r.get("name") or "")
    return m.group(1) if m else id(r)


def _var(xs):
    """Sample variance in two passes, never negative (a sum of squares minus a square can be, by rounding)."""
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def rule(r):
    if r.get("error"):
        return {"verdict": "invalid", "why": r["error"]}
    t, arms = r.get("tasks") or {}, ("history", "control")
    n = {a: sum(len(x.get(a, {}).get("gains", [])) for x in t.values()) for a in arms}
    sc = {a: sum(x.get(a, {}).get("scored", 0) for x in t.values()) for a in arms}
    if min(n.values()) < NEED:
        return {"verdict": "invalid", "why": f"{n['history']} history and {n['control']} control proposals assigned (each needs {NEED})"}
    if min(sc.values()) < SCORED:
        return {"verdict": "invalid", "why": f"only {sc['history']} history and {sc['control']} control proposals scored of {NEED} each (needs {SCORED})"}
    both = {k: x for k, x in t.items() if min(len(x.get(a, {}).get("gains", [])) for a in arms) >= PER_TASK}
    total = sum(n.values())
    inside = sum(len(x[a]["gains"]) for x in both.values() for a in arms)
    support = f"tasks compared {sorted(both)}, {inside} of {total} proposals; left out {sorted(set(t) - set(both))}"
    if inside < SUPPORT * total:
        return {"verdict": "invalid", "why": f"too little common support: {support} (needs {SUPPORT:.0%})"}
    cv = r.get("coverage") or {"recorded": total, "unknown": 0}
    known = cv["recorded"] / max(cv["recorded"] + cv["unknown"], 1)
    slots = (f"{cv['recorded']} slots recorded, {cv['unknown']} unknown"
             + (f" of {cv['reserved']} reserved" if cv.get("reserved") is not None else ""))
    if cv.get("disagree"):
        return {"verdict": "invalid", "why": f"the ledger and the proposals branch disagree: {len(cv['disagree'])} batches recorded under "
                f"this policy have no or fewer reserved slots (e.g. {cv['disagree'][0]}), so the unknown slots cannot be counted"}
    if known < COMPLETE:
        return {"verdict": "invalid", "why": f"too many slots without a record: {slots} ({known:.1%}; needs {COMPLETE:.0%})"}
    d, var, dc, psi = 0.0, 0.0, 0.0, {}
    for t_, x in both.items():
        w = sum(len(x[a]["gains"]) for a in arms) / inside
        m = {a: sum(x[a]["gains"]) / len(x[a]["gains"]) for a in arms}
        d += w * (m["history"] - m["control"])
        var += w * w * sum(_var(x[a]["gains"]) / len(x[a]["gains"]) for a in arms)
        for a, sign in (("history", 1), ("control", -1)):   # each proposal's share of the difference, summed by batch
            runs = x[a].get("runs") or [(t_, a, i) for i in range(len(x[a]["gains"]))]
            for g, b in zip(x[a]["gains"], runs):
                psi[b] = psi.get(b, 0.0) + sign * w * (g - m[a]) / len(x[a]["gains"])
        ms = {a: sum(x[a]["gains"]) / x[a]["scored"] if x[a]["scored"] else 0.0 for a in arms}
        dc += w * (ms["history"] - ms["control"])
    G = len(psi)   # the larger of the two standard errors decides: proposals taken as independent, or batches as the units
    se_b = math.sqrt(G / (G - 1) * sum(v * v for v in psi.values())) if G > 1 else 0.0
    se = max(math.sqrt(var), se_b)
    tot = {k: {a: sum(x[a][k] for x in both.values()) for a in arms} for k in ("valid", "new_best", "repaired", "scored")}
    share = {a: tot["valid"][a] / sum(len(x[a]["gains"]) for x in both.values()) for a in arms}
    why = (f"gain per assigned proposal {d:+.3f} (SE {se:.3f}); {support}; scored {sc['history']} and {sc['control']} of {NEED}; "
           f"SE taken as independent {math.sqrt(var):.3f}, by batch {se_b:.3f} ({G} batches); gain among scored only {dc:+.3f} (not deciding); valid {share['history']:.2f} against {share['control']:.2f}; "
           f"new best {tot['new_best']['history']} against {tot['new_best']['control']}; "
           f"repaired by rule {tot['repaired']['history']} against {tot['repaired']['control']}")
    c = r.get("cost") or {}
    if all(c.get(a, {}).get("known") for a in arms):   # what each arm spent (GPT review #237): calls, time, who answered
        per = {a: c[a]["gain"] / max(c[a]["attempts"], 1) for a in arms}
        why += (f"; gain per model call {per['history']:.3f} against {per['control']:.3f}; calls {c['history']['attempts']} against "
                f"{c['control']['attempts']}, model seconds {c['history']['latency_s']:.0f} against {c['control']['latency_s']:.0f}, "
                f"repair CPU seconds {c['history']['repair_cpu_s']:.0f} against {c['control']['repair_cpu_s']:.0f}; "
                f"lost before asked {c['history']['lost']} against {c['control']['lost']}; answered by "
                + " against ".join(", ".join(f"{k} {v}" for k, v in sorted(c[a]["answered_by"].items())) for a in arms)
                + "; tried last " + " against ".join(", ".join(f"{k} {v}" for k, v in sorted(c[a]["last_tried"].items())) for a in arms))
    lb = r.get("lost_batches") or [0, 0]
    if lb[1]:
        why += f"; {lb[0]} slots in {lb[1]} batches lost with no record (both arms; not in the cohort)"
    # the worst case for the unknown slots: half in each arm, history's at 0 and control's at the best gain recorded
    u, top = cv["unknown"] / 2, max([g for x in both.values() for a in arms for g in x[a]["gains"]] + [0.0])
    sums = {a: sum(sum(x[a]["gains"]) for x in both.values()) for a in arms}
    cnt = {a: sum(len(x[a]["gains"]) for x in both.values()) for a in arms}
    shift = (sums["history"] / cnt["history"] - sums["history"] / (cnt["history"] + u)) + \
            ((sums["control"] + u * top) / (cnt["control"] + u) - sums["control"] / cnt["control"])
    worst = d - shift
    why += f"; {slots}; worst case for the unknown {worst:+.3f}"
    return {"verdict": "holds" if d > 0 and d >= 2 * se and worst >= 2 * se else "fails", "why": why}
