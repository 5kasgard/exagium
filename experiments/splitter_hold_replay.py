"""Splitter hold replay (machinery as a subject, 2026-12-30): does the splitter's 7-day hold wait on the clock or on a change?

Read-only replay of the queue branch's history. Nothing in the Forge changes, no model is called, no secret is read.
"""
import json, math, os, re, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUEUE_REF = "origin/pilot/lgn-20261115"
QUEUE_PATH = "audit/2026-11-17/queue.json"
SPLITTER = "worker/split.py"
MIN_N = 15        # re-asks needed in each group before the rule decides
MIN_LIFT = 0.15   # how much more often a changed parent must yield sub-items than an unchanged one
ALPHA = 0.05      # one-sided Fisher exact test
CLOCK_YIELD = 0.25   # an unchanged re-ask that yields this often means waiting itself releases work

PLAN = ("worker/split.py asks a model to cut an open goal into worker-sized sub-items. When the model gives none, the goal is "
        "held for RETRY_DAYS (7) and then asked again, whether or not anything changed (overhead study 2026-12-26: 36 of 98 "
        "open items held; REPLAY.md names this rule as an upstream bottleneck for outside work). This replays every re-ask "
        "after a 'nothing worker-sized' mark in the queue branch's history (commits 'splitter: nothing worker-sized in ...' "
        "and 'splitter: ... proposed from ...'). A re-ask is 'changed' if, between the mark and the re-ask, what the splitter's "
        "prompt reads about the goal changed: its title, next step, status, blockers and their statuses, its sub-items with "
        "their title, status, last outcome and last result text, its retained investigation records, or its owner-feedback "
        "rounds. Not seen, because they are not in the queue: the repository listing, the ranked module context and the "
        "experiment results read from main that the prompt also shows; the listing changes almost every week. Changes to worker/split.py are reported "
        "beside it, not counted. Yield: the re-ask's commit "
        "proposed at least one sub-item for the goal. Rule: invalid if either group has fewer than 15 re-asks. holds if "
        "the changed group yields at least 0.15 more often and a one-sided Fisher exact test gives p < 0.05: retry on a "
        "change, not on the clock. fails otherwise; its why says 'clock' if unchanged re-asks still yield at least 0.25 of "
        "the time (the hold delays work a sooner retry would get) and 'neither' if not (re-asks rarely yield; the hold "
        "costs little). Secondary, reported only: re-asks whose sub-items (by split_from, with the run items that wait on them) "
        "later passed the gate (a run 'accept') or landed (a merge 'confirm', an experiment 'verdict'); re-asks with a splitter "
        "code change in between; re-asks after the full hold (at least 6.9 days) apart from earlier ones (a same-day retry, "
        "a cleared cooldown, a finished sub-item, owner feedback); and the first re-ask per goal only, since re-asks of one "
        "goal are not independent and Fisher's test assumes they are.")
HOLD_DAYS = 6.9

NOTHING = re.compile(r"^splitter: nothing worker-sized in (.+?) \(retry after")
PROPOSED = re.compile(r"^splitter: (.+?) proposed from (.+)$")


def git(*a, data=None):
    return subprocess.run(["git", "-C", ROOT, *a], input=data, capture_output=True, check=True).stdout


def ids(text):
    return [x.strip() for x in text.split(",") if x.strip()]


def events(ref=QUEUE_REF):
    """Splitter asks in time order: (commit, unix time, parent, yielded, made ids)."""
    out = []
    log = git("log", "--reverse", "--format=%H%x09%ct%x09%s", ref, "--grep=^splitter: ", "--", QUEUE_PATH).decode()
    for line in log.splitlines():
        h, t, s = line.split("\t", 2)
        m = NOTHING.match(s)
        if m:
            out += [(h, int(t), p, False, []) for p in ids(m.group(1))]
            continue
        m = PROPOSED.match(s)
        if m:
            made = ids(m.group(1))
            out += [(h, int(t), p, True, made) for p in ids(m.group(2))]
    return out


class Queues:
    """queue.json at a commit, parsed once, read through one git process."""
    def __init__(self):
        self.p = subprocess.Popen(["git", "-C", ROOT, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.cache = {}

    def at(self, rev):
        if rev not in self.cache:
            self.p.stdin.write(f"{rev}:{QUEUE_PATH}\n".encode())
            self.p.stdin.flush()
            head = self.p.stdout.readline()
            if head.rstrip().endswith(b"missing"):
                self.cache[rev] = None
            else:
                size = int(head.split()[-1])
                body = self.p.stdout.read(size)
                self.p.stdout.read(1)
                try:
                    self.cache[rev] = json.loads(body)
                except ValueError:
                    self.cache[rev] = None
        return self.cache[rev]

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def inputs(q, pid):
    """What the splitter reads about a goal, apart from its own code: the goal's fields, its blockers and its sub-items."""
    if not q:
        return None
    by = {i.get("id"): i for i in q.get("items", [])}
    p = by.get(pid)
    if p is None:
        return None
    blockers = sorted((b, by.get(b, {}).get("status")) for b in p.get("blocked_by") or [])
    last = lambda i: (i.get("runs") or [{}])[-1] or {}
    kids = sorted((i["id"], i.get("title"), i.get("status"), last(i).get("outcome"), str(last(i).get("result") or "")[:200])
                  for i in q["items"] if i.get("split_from") == pid)
    return json.dumps([p.get(k) for k in ("title", "next", "status", "investigation_records", "owner_feedback_attempts",
                                          "owner_feedback_retry")] + [blockers, kids], sort_keys=True, default=str)


def splitter_blobs(rev="HEAD"):
    """[(unix time, commit)] of worker/split.py changes on main, oldest first."""
    out = []
    for line in git("log", "--reverse", "--format=%ct %H", rev, "--", SPLITTER).decode().splitlines():
        t, h = line.split()
        out.append((int(t), h))
    return out


def code_changed(blobs, t0, t1):
    return any(t0 < t < t1 for t, _ in blobs)


def reached(final, made, pid, outcomes):
    """Any of the made items that belong to this goal (split_from in today's queue; a multi-goal commit names them all),
    or a run item waiting on one of them, has a run with one of these outcomes (the gate's 'accept', the tier's 'confirm'
    of a merge, an experiment's 'verdict')."""
    items = (final or {}).get("items", [])
    own = {i.get("id") for i in items if i.get("id") in made and i.get("split_from") == pid}
    mine = [i for i in items if i.get("id") in own or (i.get("split_from") == pid and set(i.get("blocked_by") or []) & own)]
    return any(r.get("outcome") in outcomes for i in mine for r in i.get("runs", []))


def fisher_greater(a, b, c, d):
    """One-sided p that the first row's share (a of a+b) is this high or higher, given the margins (hypergeometric)."""
    n1, n2, k = a + b, c + d, a + c
    n = n1 + n2
    tot = math.comb(n, k)
    return min(1.0, sum(math.comb(n1, x) * math.comb(n2, k - x) for x in range(a, min(n1, k) + 1)) / tot) if tot else 1.0


def run(ev=None, queue_at=None, blobs=None, final=None):
    ev = events() if ev is None else ev
    qs = None
    if queue_at is None:
        qs = Queues()
        queue_at = qs.at
    blobs = splitter_blobs() if blobs is None else blobs
    final = queue_at(QUEUE_REF) if final is None else final
    last = {}
    pairs = []
    for h, t, pid, yielded, made in ev:
        prev = last.get(pid)
        if prev and not prev[3]:   # a re-ask after a 'nothing worker-sized' mark
            before, after = inputs(queue_at(prev[0]), pid), inputs(queue_at(h + "^"), pid)
            if before is not None and after is not None:
                pairs.append({"parent": pid, "mark": prev[0][:10], "reask": h[:10], "at": t, "gap_days": round((t - prev[1]) / 86400, 2),
                              "changed": before != after, "code_changed": code_changed(blobs, prev[1], t),
                              "yielded": yielded, "passed_gate": yielded and reached(final, made, pid, ("accept",)),
                              "landed": yielded and reached(final, made, pid, ("confirm", "verdict"))})
        last[pid] = (h, t, pid, yielded, made)
    if qs:
        qs.close()
    held_now = sorted(p for p, e in last.items() if not e[3])

    def group(rows):
        n, y = len(rows), sum(r["yielded"] for r in rows)
        return {"n": n, "yielded": y, "share": round(y / n, 3) if n else None,
                "passed_gate": sum(r["passed_gate"] for r in rows), "landed": sum(r["landed"] for r in rows),
                "median_gap_days": sorted(r["gap_days"] for r in rows)[n // 2] if n else None}
    ch, un = [r for r in pairs if r["changed"]], [r for r in pairs if not r["changed"]]
    full = [r for r in pairs if r["gap_days"] >= HOLD_DAYS]
    first, seen = [], set()
    for r in pairs:
        if r["parent"] not in seen:
            seen.add(r["parent"])
            first.append(r)
    strata = {name: {"changed": group([r for r in rows if r["changed"]]), "unchanged": group([r for r in rows if not r["changed"]])}
              for name, rows in (("full_hold", full), ("early", [r for r in pairs if r["gap_days"] < HOLD_DAYS]),
                                 ("first_per_goal", first))}
    return {"asks": len(ev), "reasks": len(pairs), "goals": len(seen), "changed": group(ch), "unchanged": group(un), "strata": strata,
            "code_only": group([r for r in un if r["code_changed"]]), "neither_changed": group([r for r in un if not r["code_changed"]]),
            "last_ask_was_nothing": len(held_now), "pairs": pairs}


def rule(r):
    c, u = r["changed"], r["unchanged"]
    if c["n"] < MIN_N or u["n"] < MIN_N:
        return {"verdict": "invalid", "why": f"too few re-asks: changed {c['n']}, unchanged {u['n']} (need {MIN_N} each)"}
    p = fisher_greater(c["yielded"], c["n"] - c["yielded"], u["yielded"], u["n"] - u["yielded"])
    say = f"changed {c['yielded']}/{c['n']} ({c['share']}) vs unchanged {u['yielded']}/{u['n']} ({u['share']}), one-sided p={p:.4f}"
    if c["share"] - u["share"] >= MIN_LIFT and p < ALPHA:
        return {"verdict": "holds", "why": f"change: {say}"}
    return {"verdict": "fails", "why": f"{'clock' if u['share'] >= CLOCK_YIELD else 'neither'}: {say}"}
