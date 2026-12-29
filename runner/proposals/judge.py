"""Judge proposals by PLAN.md's fixed measures, and write the leaderboard (queue P5). No secrets; reads JSON only.
python3 -I judge.py one NAME EXTRACT_STATUS REPRODUCE.json DEV.json OUT.json [TASK]   -> one proposal's verdict
python3 -I judge.py board DIR                                                 -> DIR/LEADERBOARD.md from DIR/*/result.json
Valid: extracted, trained twice to identical weights, and dev accuracy above the floor by at least 3 SE (paired with the
floor's items). Beats a baseline: above label-linear by more than 2 paired SE."""
import glob, hashlib, json, math, os, re, sys

# The best known method per task, which a proposal must beat to count as new rather than a rediscovery (P5d,
# 2026-12-02: on text's sealed test split a Kneser-Ney reference beat the loop's best proposal by 4.4 SE,
# runner/results/2026-12-02-p5d/). Tasks without an entry are judged against label-linear only, as before.
BAR = {"text": ("label-kn", "an interpolated modified Kneser-Ney character n-gram (Chen & Goodman 1998); dev 0.5157")}


# The runner has already verified the actual files against these digests.
# Retain only train/dev and the label checker, not the sealed test digests.
SCOPE_FILES = ("train.in", "train.key", "dev.in", "dev.key")
RECORD_PARSER = "runner/records.py"
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
TASK_NAME = re.compile(r"[a-zA-Z0-9_-]+\Z")
LABEL_CHECKER = "runner/checkers/label.py"
# Run 44486290814 head 8f46c378151ce1317e52261cd02efc00834f3aac:
# the old exact records.py is a byte-for-byte prefix of the current file;
# only clustered_se (not used by the label checker) was appended. Retain
# raw digests in score_scope, normalise only this audited equivalent pair.
PARSER_EQUIV_CHECKER = "93de3ccb66421cf7cf3d8dd20acb0013daf4ee94ad5f7678d0a8a9ef5d908c2f"
PARSER_EQUIV = {
    "a8f6886b193e673aa035de6496b222a7f8717dd0fdc12c35ede563abbdf68089":
        "c998fc703cbcb1c84311a0a32777fe45df5cf4bb3d39e427a3e883ac9ce92f44"}

CODE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def scope_id(scope):
    """Stable train/dev + label-checker identity. None means unverified, never a wildcard."""
    if not isinstance(scope, dict) or set(scope) != {"task", "data", "checker_sha256", "records_sha256"}:
        return None
    task, data, checker = scope["task"], scope["data"], scope["checker_sha256"]
    if not isinstance(task, str) or not TASK_NAME.fullmatch(task) or not isinstance(data, dict) or set(data) != set(SCOPE_FILES):
        return None
    if not all(isinstance(h, str) and SHA256.fullmatch(h) for h in (*data.values(), checker, scope["records_sha256"])):
        return None
    comparison = dict(scope)
    if checker == PARSER_EQUIV_CHECKER:
        comparison["records_sha256"] = PARSER_EQUIV.get(scope["records_sha256"], scope["records_sha256"])
    return hashlib.sha256(json.dumps(comparison, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def dev_provenance(dev):
    """Read exact observed-dataset provenance from runner/run.py evaluate's own JSON.
    Missing, duplicate or malformed required digests cannot certify a score.
    No inference from the proposal name, record count, rounded accuracy, prompt or current card.
    """
    if not isinstance(dev, dict) or dev.get("split") != "dev":
        return {}
    task = dev.get("task")
    if not isinstance(task, str) or not TASK_NAME.fullmatch(task):
        return {}
    paths = {f"built/{task}/{f}": f for f in SCOPE_FILES}
    required = {*paths, LABEL_CHECKER, RECORD_PARSER, f"tasks/{task}/card.json"}
    digests = dev.get("digests")
    if not isinstance(digests, list):
        return {}
    got = {}
    for entry in digests:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            return {}
        name = entry["name"]
        if name not in required:
            continue
        h = entry.get("sha256")
        if name in got or not isinstance(h, str) or not SHA256.fullmatch(h):
            return {}
        got[name] = h
    if set(got) != required:
        return {}
    scope = {"task": task, "data": {f: got[path] for path, f in paths.items()}, "checker_sha256": got[LABEL_CHECKER], "records_sha256": got[RECORD_PARSER]}
    return {"score_scope": scope, "score_card_sha256": got[f"tasks/{task}/card.json"],
            "score_run_id": dev.get("run_id")}


def card_scope(task, root=CODE_ROOT):
    """Intended current scope, not evidence that a particular result was evaluated on it."""
    if not isinstance(task, str) or not TASK_NAME.fullmatch(task):
        return None
    try:
        with open(os.path.join(root, "tasks", task, "card.json")) as f:
            c = json.load(f)
        if c.get("task") != task or c.get("checker") != "label":
            return None
        with open(os.path.join(root, LABEL_CHECKER), "rb") as f:
            checker = hashlib.sha256(f.read()).hexdigest()
        with open(os.path.join(root, RECORD_PARSER), "rb") as f:
            parser = hashlib.sha256(f.read()).hexdigest()
        scope = {"task": task, "data": {k: c["data"][k] for k in SCOPE_FILES},
                 "checker_sha256": checker, "records_sha256": parser}
        return scope if scope_id(scope) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def record_scope(r, attempts=False):
    """A measured row uses only the runner's score scope. A pre-score candidate failure
    can use a separately recorded intended attempt scope, for allocation only."""
    if r.get("score_scope_error") or r.get("judge_error"):
        return None
    scope = r.get("score_scope")
    if scope is None and attempts and r.get("mean") is None and not r.get("valid") and not r.get("score_scope_error") and not r.get("judge_error"):
        scope = r.get("attempt_scope")
    if not isinstance(scope, dict) or scope.get("task") != r.get("task"):
        return None
    return scope_id(scope)


def score_fingerprint(scores):
    """Content fingerprint of the exact ordered score vector. Normalise 0/1
    through float so bit-packed and JSON-list scores have the same identity."""
    if not isinstance(scores, list) or not all(isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(x) and 0 <= x <= 1 for x in scores):
        return None
    return hashlib.sha256(json.dumps([float(x) for x in scores], separators=(",", ":")).encode()).hexdigest()


def score_vector(candidate):
    items = candidate.get("items")
    if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
        return {}
    scores = [x.get("score") for x in items]
    digest = score_fingerprint(scores)
    return {"score_vector_sha256": digest, "score_n": len(scores)} if digest is not None else {}


def paired(a, b):
    """mean and SE of the per-item difference a - b; the two must cover the same items (review 44486820706, 2)."""
    if len(a) != len(b) or not a:
        raise ValueError(f"paired lists differ in length ({len(a)} vs {len(b)})")
    d = [x["score"] - y["score"] for x, y in zip(a, b)]
    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    return m, sd / math.sqrt(n)


def clustered_se(diffs, writers):
    """mean and SE of the per-item differences when items are grouped by writer: each writer's sum of deviations from the
    mean is one cluster, with the G/(G-1) small-sample correction. Same mean and SE convention as paired(). None with fewer
    than 2 writers."""
    if len(diffs) != len(writers) or not diffs:
        raise ValueError(f"clustered lists differ in length ({len(diffs)} vs {len(writers)})")
    n = len(diffs)
    m = sum(diffs) / n
    sums = {}
    for d, w in zip(diffs, writers):
        sums[w] = sums.get(w, 0.0) + (d - m)
    g = len(sums)
    if g < 2:
        return None
    v = g / (g - 1) * sum(s * s for s in sums.values()) / (n * n)
    return m, math.sqrt(v)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


# runner/run.py's Failed messages that only the candidate's own code causes. A missing reproduce.json or dev.json after
# one of these is the proposal failing, not the scoring job (2026-11-24: 59 of the 63 "not scored" rows on the proposals
# branch were train.py tracebacks or infer exit 3/139, so model crashes had left the valid rate's denominator since F038).
# Anything else stays "not scored" (F038 kept): timer, jail, checker, compile, OOM kills, imports, disk.
OWN_FAULT = ("wrote no weights.bin", "used more than one CPU", ": output is malformed",
             "with N = 0 it must write no records", "a timing run's output is malformed",
             "with the items reordered its per-item scores change",
             ": timer output limit exceeded")   # #114: a candidate that floods stdout fails on its own output (review 2026-11-24)
INFER_EXIT = re.compile(r": infer exited (\d+)$")
INFRA_STATUS = {137, 143}   # SIGKILL/SIGTERM: an OOM kill or a runner stop, not the candidate (review 2026-11-24)
# a Python exception in train.py that is a programming error, not the environment (ImportError, OSError, MemoryError...)
CODE_ERRORS = re.compile(r"^(IndexError|ValueError|TypeError|KeyError|ZeroDivisionError|AttributeError|NameError|"
                         r"UnboundLocalError|AssertionError|SyntaxError|IndentationError|OverflowError|FloatingPointError|"
                         r"struct\.error|numpy\.linalg\.LinAlgError|LinAlgError|StopIteration|RecursionError|NotImplementedError)\b")


NO_REPLY = re.compile(r"^\(no reply: status (\w+): (.*)", re.S)


def no_reply(text):
    """Why a proposal has no model reply at all (propose.py's own line, "(no reply: status 400: ..."), or None if the
    model answered. A provider error is not a failed idea: nothing was proposed, so nothing was tested. Measured
    2026-12-22 on the proposals branch: 2,708 of 8,567 recorded proposals had no reply, 2,029 of them in one unbroken
    run (NVIDIA answered "DEGRADED function cannot be invoked" from 2026-12-19 15:49Z to 12-21 08:07Z, 677 workflow
    runs); each was counted as an invalid proposal, and arms.py retired every task and stopped the proposer on them.
    Status 200 stays the proposal's own failure: the model answered and spent its output limit without a program."""
    m = NO_REPLY.match(text or "")
    if not m or m.group(1) == "200":
        return None
    return f"no model reply: status {m.group(1)}: {' '.join(m.group(2).split())}"[:200]


REPLY_HEAD = 2000   # how much of reply.md no_reply() reads: propose.py's own "(no reply:" line comes first


def unanswered(r):
    """Whether record r may be a call the provider never answered, so that its reply.md decides. Shared with store/build.py
    (2026-12-23 review of #697: the store had its own condition, and the two could read one record differently)."""
    return r.get("extracted") is False and not str(r.get("not_scored_why") or "").startswith("no model reply")


def with_reply(r, reply_text):
    """r read beside the first REPLY_HEAD characters of its reply.md: an unanswered call becomes not scored, with the
    provider's error as the reason. load_result and store/build.py both go through here."""
    if unanswered(r):
        why = no_reply((reply_text or "")[:REPLY_HEAD])
        if why:
            return dict(r, extract="not scored", not_scored_why=why)
    return r


def _reply_text(path):
    """The first REPLY_HEAD characters of the reply.md in the same folder as path; None if there is none."""
    try:
        with open(os.path.join(os.path.dirname(path), "reply.md"), errors="replace") as f:
            return f.read(REPLY_HEAD)
    except OSError:
        return None


def _reply_beside(path):
    """no_reply() for the reply.md in the same folder as path (reproduce.json, result.json); None if there is none."""
    t = _reply_text(path)
    return no_reply(t) if t is not None else None


def _wrote(path):
    """{"model": the model that gave the reply} from propose.py's file in the same folder as path, or {} without one."""
    try:
        return {"model": open(os.path.join(os.path.dirname(path), "model")).read().strip()[:80]}
    except OSError:
        return {}


ATTEMPTS = 8   # propose.py makes at most two calls a proposal (repair.py) times two models; more is kept as a count


def _assigned(path):
    """What propose.py fixed before its first call (assignment.json: the arm, the history text's sha256, the trial's rule) and
    this proposal's own calls in order (attempts.jsonl: model, status, latency, usage), from the folder of path. A result
    without them was made before 2026-12-25."""
    v, d = {}, os.path.dirname(path)
    try:
        a = json.load(open(os.path.join(d, "assignment.json")))
        v["assignment"] = {k: a.get(k) for k in ("arm", "history_sha256", "policy")}
    except FileNotFoundError:
        pass
    except (OSError, ValueError, AttributeError):   # there, but not readable: kept as such, never as a slot of no trial
        v["assignment"] = {"arm": None, "history_sha256": None, "policy": None, "unreadable": True}
    try:
        with open(os.path.join(d, "attempts.jsonl")) as f:
            rows = [json.loads(x) for x in f if x.strip()]
        v["attempts"] = [{k: r.get(k) for k in ("model", "status", "latency_s", "usage")} for r in rows[:ATTEMPTS]]
        v["n_attempts"] = len(rows)
    except (OSError, ValueError, AttributeError):
        pass
    return v


def restore(manifest, replies):
    """For each slot of manifest.jsonl (propose.py --assign-only) with no replies/<k>/task, write its task, arm and assignment
    there, so the record job keeps it as assigned and lost. Returns the slots written. Lines that do not fit are skipped."""
    done = []
    for line in open(manifest):
        try:
            a = json.loads(line)
            k, task, arm = int(a["k"]), str(a["task"]), str(a["arm"])
        except (ValueError, KeyError, TypeError):
            continue
        if not (0 <= k < 100 and re.fullmatch(r"[a-z0-9_]{1,40}", task) and arm in ("history", "control", "baseline", "packet")):
            continue
        d = os.path.join(replies, str(k))
        if os.path.exists(os.path.join(d, "task")):
            continue
        os.makedirs(d, exist_ok=True)
        for f, t in (("task", task), ("shown", arm)):
            with open(os.path.join(d, f), "w") as fh:
                fh.write(t)
        with open(os.path.join(d, "assignment.json"), "w") as fh:
            json.dump({x: a.get(x) for x in ("k", "task", "arm", "policy", "history_sha256")}, fh)
        done.append(k)
    return done


def load_result(path):
    """One recorded result. A record made before no_reply() existed says "missing block(s)" where the provider gave no
    answer: it is read as not scored. So is one whose score job never ran (propose.yml then writes "not scored" and no
    reason), or a dead batch would look like the end of an outage. The file itself is never rewritten."""
    r = json.load(open(path))
    return with_reply(r, _reply_text(path)) if unanswered(r) else r


def own_fault(log_path, name):
    """The candidate's own failure line from a step's log (reproduce.txt / dev.txt next to its json), or None.
    Only the first FAILED line is read: run.py prints one and exits, and anything after it is the candidate's own
    stderr quoted inside the message. That quoted text can at worst turn a crash into "not scored", which is how
    every crash was counted before this check (review 2026-11-24, 6)."""
    try:
        with open(log_path, errors="replace") as f:
            lines = f.read(200_000).splitlines()
    except OSError:
        return None
    first = next((i for i, l in enumerate(lines) if l.startswith("FAILED: ")), None)
    if first is None:
        return None
    line = lines[first]
    if not (line.startswith(f"FAILED: {name}:") or line.startswith(f"FAILED: {name} on ")):
        return None
    if line.endswith(": train.py exited 1:"):   # an uncaught Python exception; its type is the stderr's last line
        last = next((l for l in reversed(lines[first + 1:]) if l.strip() and not l.startswith("exit ")), "")
        return line[:300] if CODE_ERRORS.match(last) else None
    m = INFER_EXIT.search(line)
    if m:
        return line[:300] if int(m.group(1)) not in INFRA_STATUS else None
    return line[:300] if any(k in line for k in OWN_FAULT) else None


def one(name, extract_status, rep_path, dev_path, task=""):
    v = {"name": name, "task": task, **_wrote(rep_path), "extracted": extract_status == "extracted", "extract": extract_status,
         "reproduced": False, "valid": False, "beats_linear": False}
    attempted = card_scope(task)
    if attempted:
        v["attempt_scope"] = attempted
    try:   # what the prompt showed (propose.py --history): kept in the record, or the two arms could not be compared
        shown = open(os.path.join(os.path.dirname(rep_path), "shown")).read().strip()
    except OSError:
        shown = ""
    if shown in ("history", "control", "packet"):
        v["arm"] = shown
    v.update(_assigned(rep_path))
    if extract_status.startswith("not extracted:") and "fixes.json does not fit" in extract_status:
        # recorded edits that no longer fit their reply: a fault of the record, not of the idea (also after a cut-off prefix)
        v.update(extract="not scored", not_scored_why=extract_status[len("not extracted: "):])
        return v
    if not v["extracted"]:
        why = _reply_beside(rep_path)   # reply.md sits beside reproduce.json in out/<k>/
        if _reply_text(rep_path) is None and os.path.exists(os.path.join(os.path.dirname(rep_path), "assignment.json")):
            # assigned, never answered: lost, not a failed idea
            asked = os.path.exists(os.path.join(os.path.dirname(rep_path), "asked"))
            why = "no reply recorded: " + ("the job stopped during this proposal's call" if asked else "the batch stopped before this proposal")
        if why:
            v.update(extract="not scored", not_scored_why=why)
        return v
    if not os.path.exists(rep_path):
        why = own_fault(os.path.splitext(rep_path)[0] + ".txt", name)
        if why:   # the proposal's own code failed: not reproduced, counted as not valid
            v["failed_why"] = why
            return v
        # F038 (review 2026-11-22): the reproduce step never wrote its output (valgrind or the jail failed mid-job);
        # that is infrastructure, not the proposal - not scored, so infra faults cannot lower the valid rate
        v["extract"] = "not scored"
        v["not_scored_why"] = "reproduce.json missing"
        return v
    rep = [r for r in json.load(open(rep_path)) if r.get("candidate") == name]
    v["reproduced"] = bool(rep) and all(r.get("identical") for r in rep)
    if not v["reproduced"]:
        return v
    if not os.path.exists(dev_path):
        why = own_fault(os.path.splitext(dev_path)[0] + ".txt", name)
        if why:
            v["failed_why"] = why
            return v
        v["extract"] = "not scored"   # F038: dev.json missing is the same class: infrastructure, not the proposal
        v["not_scored_why"] = "dev.json missing"
        return v
    dev = json.load(open(dev_path))
    v.update(dev_provenance(dev))
    if not v.get("score_scope"):
        v["score_scope_error"] = "missing or invalid guarded dev digests"
    elif attempted and v["score_scope"] != attempted:
        v["score_scope_error"] = "scored dev scope differs from score checkout"
    if attempted and v.get("score_scope_error"):
        v.update(extract="not scored", not_scored_why=v["score_scope_error"])
        return v
    c = dev["candidates"].get(name)
    if not c or "items" not in c:
        v["score_scope_error"] = "named candidate has no item scores"
        if attempted:
            v.update(extract="not scored", not_scored_why=v["score_scope_error"])
        return v
    v.update(score_vector(c))
    if not v.get("score_vector_sha256"):
        v["score_scope_error"] = "candidate has no valid score vector"
        if attempted:
            v.update(extract="not scored", not_scored_why=v["score_scope_error"])
            return v
    floor = dev["candidates"][dev["floor"]["baseline"]]
    lin = dev["candidates"].get("label-linear")
    try:
        mf, sf = paired(c["items"], floor["items"])
    except ValueError as e:
        v["judge_error"] = str(e)
        return v
    v.update(task=dev["task"], mean=c["mean"], se=c["se"], ir_per_item=c.get("ir_per_item"),
             ns_per_item=c.get("ns_per_item"), over_floor=mf, over_floor_se=sf)
    n = dev.get("n") or len(c["items"])
    if c.get("ir_n") and c.get("ns_n"):   # startup included (loop.py's decision measures; GLM F054): recorded for the decision
        v.update(ir_per_item_with_startup=c["ir_n"] / n, ns_per_item_with_startup=sum(c["ns_n"]) / len(c["ns_n"]) / n)
    v["valid"] = mf >= 3 * sf and mf > 0
    if lin:
        ml, sl = paired(c["items"], lin["items"])
        v.update(over_linear=ml, over_linear_se=sl, beats_linear=v["valid"] and ml > 2 * sl)
    # every other candidate scored in the same dev run (baselines, the bar, and on a task with no committed family table
    # the families too: runner/proposals/arms.py refs-cands): the measured reference arms.py judges gains against
    v["refs"] = {k: {"mean": x["mean"], "se": x["se"], "ir_per_item": x.get("ir_per_item")}
                 for k, x in dev["candidates"].items()
                 if k not in (name, dev["floor"]["baseline"]) and isinstance(x, dict) and "mean" in x and "se" in x}
    bar = BAR.get(dev["task"], (None,))[0]
    if bar and bar != name and bar in dev["candidates"]:
        mb, sb = paired(c["items"], dev["candidates"][bar]["items"])
        v.update(bar=bar, over_bar=mb, over_bar_se=sb, beats_bar=v["valid"] and mb > 2 * sb)
    return v


COST = "ir_per_item_with_startup"   # whole-run Ir/item ranks the front (decided by data 2026-11-22, audit F054 / R4):
# on all 165 valid proposals with both counts the front was the same under either and the order almost unchanged
# (Spearman 0.9996 optdigits, 0.99996 text, 1.0 adult; startup adds 143-177 Ir/item on optdigits, 21-28 on text and
# adult), and the marginal count can be gamed by moving work into the N=0 run (loop.py's schema: informational only).
# The marginal count stays on the board, unranked.


def _same_scope(a, b):
    return (a["_scope"] if "_scope" in a else record_scope(a)) == (b["_scope"] if "_scope" in b else record_scope(b))


def _beaten(p, b, key):
    return b is not p and b["task"] == p["task"] and _same_scope(p, b) and b["mean"] >= p["mean"] - p["se"] and b[key] < p[key]


def repaired(d):
    """{"fixes": n, "after_repair": True} if a proposal was edited by rule before it was scored (known_fix.py): the program is
    reply.md with these applied, and the outcome is the repaired program's, not the model's own (which crashed on the first
    edit's line). A result without the keys was scored as the model wrote it, so the two are counted apart."""
    try:
        n = len(json.load(open(os.path.join(d, "fixes.json"))))
    except (OSError, ValueError, TypeError):
        return {}
    v = {"fixes": n, "after_repair": n > 0}
    try:   # the reruns' wall and CPU seconds (propose.yml): a repair is computation spent, counted beside the outcome
        c = json.load(open(os.path.join(d, "repair_cost.json")))
        v["repair_cost"] = {k: c[k] for k in ("reruns", "wall_s", "cpu_s")}
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return v


def fronts(rs):
    """(front, provisional, rescore) over valid proposals, on their task's accuracy-cost front: no other valid proposal on
    the same task at least as accurate (within the candidate's 1 SE) and cheaper in whole-run Ir/item. confirm/PLAN.md
    rule 2, applied among proposals; beats-linear alone rewarded 30-266x instruction blowups (GLM F101).
    A result scored before the whole-run count was recorded competes with its marginal cost plus the task's measured
    startup floor (the smallest startup cost measured there; the do-nothing baseline's is about the same, so only a
    libc-free program could start cheaper) (review 2026-11-22: leaving such results out put 5 points on the front
    that they beat by more than any startup spread). Then:
      front: has the whole-run count and nothing beats it;
      provisional: has it, and only lower-bound results beat it (a rescore of those decides);
      rescore: has no whole-run count and nothing beats it at that floor."""
    v = [dict(r, _scope=record_scope(r)) for r in rs if r.get("valid") and r.get("ir_per_item") and "mean" in r]
    low = {}
    for r in v:
        if r.get(COST):
            key = (r["task"], r["_scope"])
            low[key] = min(low.get(key, float("inf")), r[COST] - r["ir_per_item"])
    v = [dict(r, _c=r[COST] if r.get(COST) else r["ir_per_item"] + max(0.0, low.get((r["task"], r["_scope"]), 0.0))) for r in v]
    top = {p["name"] for p in v if not any(_beaten(p, b, "_c") for b in v)}
    front = {p["name"] for p in v if p["name"] in top and p.get(COST)}
    rescore = {p["name"] for p in v if p["name"] in top and not p.get(COST)}
    prov = {p["name"] for p in v if p["name"] not in top and p.get(COST)
            and all(not b.get(COST) for b in v if _beaten(p, b, "_c"))}
    return front, prov, rescore


def front(rs):
    return fronts(rs)[0]


def recount(rs):
    """Old results (no whole-run count) on the front at the measured startup floor: listed for a rescore, never dropped."""
    return fronts(rs)[2]


_PROP_RE = re.compile(r"^prop-(\d+)-(\d+)$")


def _proposal_sort_key(r):
    name = str(r.get("name") or "")
    m = _PROP_RE.match(name)
    if m:
        return (1, int(m.group(1)), int(m.group(2)), name)
    return (0, 0, 0, name)


def rolling_verdict(rs, front_set, window=1000):
    """Rolling keep/switch verdict over the trailing `window` scored proposals by run id (S1-01)."""
    ordered = sorted(rs, key=_proposal_sort_key)
    recent = ordered[-window:] if window > 0 else []
    hits = sum(1 for r in recent if r["name"] in front_set or bool(r.get("beats_bar")))
    verdict = "SWITCH" if len(rs) >= window and hits == 0 else "KEEP"
    return {"window": window, "total": len(rs), "evaluated": len(recent),
            "front_hits": hits, "verdict": verdict}


def board(d):
    paths = sorted(glob.glob(os.path.join(d, "*", "result.json")))
    allr = [(p, load_result(p)) for p in paths]
    # "not scored" means the scoring job failed (e.g. a package mirror returned 503), not the proposal: it is pending a
    # rescore and stays out of the counts, so infrastructure faults can't lower the valid rate (2026-11-19, runs 44520331877, 44522134169)
    rs_pairs = [(p, r) for p, r in allr if r.get("extract") != "not scored"]
    rs = [r for _, r in rs_pairs]
    outages = [r["name"] for _, r in allr if str(r.get("not_scored_why") or "").startswith("no model reply")]
    pending = [r["name"] for _, r in allr if r.get("extract") == "not scored" and r["name"] not in set(outages)]
    n, k = len(rs), sum(r["valid"] for r in rs)
    lo, hi = wilson(k, n)
    calls = sum(r.get("calls", 1) for r in rs)
    fr, prov, rc = fronts(rs)
    design = {}
    for p, r in rs_pairs:
        folder = os.path.dirname(p)
        tp, ip = os.path.join(folder, "train.py"), os.path.join(folder, "infer.c")
        design[r["name"]] = None
        if os.path.exists(tp) and os.path.exists(ip):
            h = hashlib.sha256()
            with open(tp, "rb") as f:
                h.update(f.read())
            with open(ip, "rb") as f:
                h.update(f.read())
            design[r["name"]] = h.hexdigest()
    first_seen, dup = {}, {}
    for r in rs:
        h = design.get(r["name"])
        if h is None:
            continue
        if h in first_seen:
            dup[r["name"]] = first_seen[h]
        else:
            first_seen[h] = r["name"]
    valid_hashes = [design.get(r["name"]) for r in rs if r.get("valid")]
    distinct = len({h for h in valid_hashes if h is not None}) + sum(1 for h in valid_hashes if h is None)
    lines = ["# P5 proposals: leaderboard (generated by runner/proposals/judge.py; rules in runner/proposals/PLAN.md on main)", "",
             f"Proposals: {n}. Valid: {k} (rate {k / n if n else 0:.2f}, 95% Wilson {lo:.2f}-{hi:.2f}). "
             f"Beat label-linear: {sum(r['beats_linear'] for r in rs)}. Beat the best known method of their task "
             f"({', '.join(f'{b[0]} on {t}' for t, b in BAR.items())}, scored from 2026-12-02): "
             f"{sum(bool(r.get('beats_bar')) for r in rs)}. Free calls per valid: "
             f"{calls / k if k else float('inf'):.1f}. On the accuracy-cost front of their task: {len(fr)} "
             f"(no other valid proposal at least as accurate within 1 SE and cheaper in whole-run Ir/item, startup "
             f"included; the marginal Ir/item is shown, not ranked).", "",
             f"Distinct designs: {distinct} (of {k} valid).", "",
             f"Scope: {sum(record_scope(r) is not None for r in rs)} verified measured rows; " 
             f"{sum(record_scope(r) is None for r in rs)} unverified historical/failed attempts. " 
             "Front comparisons separate verified data/checker cohorts; unverified legacy front points are historical proxies, " 
             "not verified comparable evidence.", ""]
    fixed = [r for r in rs if r.get("fixes")]
    if fixed:
        lines += [f"Repaired by rule before scoring (runner/proposals/known_fix.py; the program is reply.md with fixes.json applied): "
                  f"{len(fixed)}, valid {sum(bool(r.get('valid')) for r in fixed)}, on the front "
                  f"{', '.join(r['name'] for r in fixed if r['name'] in fr) or 'none'}.", ""]
    if rc or prov:
        lines += [f"Scored before the whole-run count was recorded, on the front at the task's measured startup floor "
                  f"(marginal Ir/item plus the smallest startup cost measured on the task; front column 'rescore'): {len(rc)}"
                  + (f" ({', '.join(sorted(rc))})" if rc else "") + f". Beaten only by those, so decided by their rescore "
                  f"(front column 'provisional'): {len(prov)}.", ""]
    if pending:
        lines += [f"Not scored (scoring job failed; pending a rescore, not counted): {', '.join(pending)}.", ""]
    if outages:
        lines += [f"No model reply (provider error, nothing was proposed; not counted): {len(outages)}, the latest "
                  f"{max(outages, key=lambda n: _proposal_sort_key({'name': n}))}.", ""]
    rv = rolling_verdict(rs, fr)
    lines += [f"Rolling (last {rv['window']} proposals): {rv['front_hits']} on the front -> {rv['verdict']} "
              "(S1-01; window sourced from 13 front entries in 4,694 proposals).", ""]
    if n >= 20:
        first = rs[:20]
        kv = sum(r["valid"] for r in first)
        lines += [f"First 20: {kv} valid -> {'KEEP the one-call proposer' if kv >= 2 else 'SWITCH to an agent harness'} "
                  "(rule fixed in PLAN.md).", ""]
    lines += ["| proposal | task | extracted | reproduced | valid | dev accuracy | vs linear | Ir/item whole run | "
              "Ir/item marginal | ns/item | front | dup of |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        acc = f"{r['mean']:.4f} ± {r['se']:.4f}" if "mean" in r else ""
        vl = f"{r['over_linear']:+.4f} ± {r['over_linear_se']:.4f}" if "over_linear" in r else ""
        ir = f"{r['ir_per_item']:.0f}" if r.get("ir_per_item") else ""
        ns = f"{r['ns_per_item']:.0f}" if r.get("ns_per_item") else ""
        whole = f"{r[COST]:.0f}" if r.get(COST) else ""
        fc = "rescore" if r["name"] in rc else "provisional" if r["name"] in prov else r["name"] in fr
        lines.append(f"| {r['name']} | {r.get('task', '')} | {r['extracted']} | {r['reproduced']} | {r['valid']} | {acc} | {vl} | {whole} | {ir} | {ns} | {fc} | {dup.get(r['name'], '')} |")
    open(os.path.join(d, "LEADERBOARD.md"), "w").write("\n".join(lines) + "\n")
    return n, k


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "bar":   # the task's best-known baseline name, or nothing (propose.yml scores it beside the proposal)
        print(BAR.get(a[1], ("",))[0])
    elif a[0] == "lost":   # propose.yml record job: slots the manifest assigned and the replies never brought back
        print("slots restored from the manifest:", restore(a[1], a[2]))
    elif a[0] == "one":
        v = dict(one(a[1], a[2], a[3], a[4], a[6] if len(a) > 6 else ""), **repaired(os.path.dirname(a[3])))
        json.dump(v, open(a[5], "w"), indent=1)
        print(json.dumps(v))
    else:
        print("proposals %d, valid %d" % board(a[1]))
