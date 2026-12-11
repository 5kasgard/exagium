#!/usr/bin/env python3
"""One-queue checker and renderer. Usage: python3 render.py queue.json > QUEUE.md   (exit 1 if the file is invalid).
Checks: unique ids, known values, blockers and 'informs' links that exist, no cycles, a next step and refs on every item.
Batches: related items done together (one checkout, one review, one CI run), ordered by the work they unlock.
Order: can run now (by optional priority, then how many open items it unlocks, directly or through others, then value, then cost), waiting on a blocker, needs the owner, scheduled, parked, done."""
import json, sys

KIND = {'test', 'build', 'fix', 'doc', 'infra', 'decision'}
STATUS = {'open', 'in progress', 'blocked', 'review', 'escalated', 'waiting on the owner', 'scheduled', 'parked', 'done', 'proposed'}   # review/escalated: worker/transitions.py (Q60); proposed: worker/generate.py (P27)
NEEDS = {'free', 'paid API', 'subscription usage', 'the owner', 'other people'}
VALUE = {'high': 0, 'medium': 1, 'low': 2}
SEV = {'critical', 'major', 'minor', 'none'}

q = json.load(open(sys.argv[1]))
items = q['items']
errs = []
ids = [i['id'] for i in items]
if len(ids) != len(set(ids)):
    errs.append('duplicate ids: ' + ', '.join(sorted({x for x in ids if ids.count(x) > 1})))
by = {i['id']: i for i in items}


def transition_check():
    """Every status change against the last commit must be a move worker/transitions.py allows, recorded as a run with its
    outcome (Q60: chat edits used to bypass the table). A claim is an event too (P37b, after PR #139): open -> in progress needs a run entry with outcome 'claim'."""
    import os, subprocess, importlib.util
    here = os.path.dirname(os.path.abspath(sys.argv[1]))
    rel = subprocess.run(['git', '-C', here, 'ls-files', '--full-name', os.path.basename(sys.argv[1])], capture_output=True, text=True).stdout.strip()
    prev = subprocess.run(['git', '-C', here, 'show', f'HEAD:{rel}'], capture_output=True, text=True) if rel else None
    if not prev or prev.returncode:
        return ['note: no committed queue to compare with; transition check skipped']
    src = os.environ.get('EXAGIUM_TRANSITIONS')
    if not src:
        t = subprocess.run(['git', '-C', here, 'show', 'origin/main:worker/transitions.py'], capture_output=True, text=True)
        if t.returncode:   # a clone of the queue branch only: fetch main's file; fail closed if it cannot be had
            subprocess.run(['git', '-C', here, 'fetch', '-q', '--depth', '1', 'origin', 'main'], capture_output=True)
            t = subprocess.run(['git', '-C', here, 'show', 'FETCH_HEAD:worker/transitions.py'], capture_output=True, text=True)
        if t.returncode:
            return ['worker/transitions.py not reachable (origin/main): the transition check cannot run, so the queue is refused']
        src = os.path.join(os.environ.get('TMPDIR', '/tmp'), 'exagium_transitions.py')
        open(src, 'w').write(t.stdout)
    spec = importlib.util.spec_from_file_location('exagium_transitions', src)
    T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
    old = {i['id']: i for i in json.loads(prev.stdout)['items']}
    bad = []
    for i in items:
        o = old.get(i['id'])
        if not o:   # born: open, or proposed by the generator, else its run log must say how it got here (P37b)
            last = (i.get('runs') or [{}])[-1]
            if i['status'] not in ('open', 'proposed') and last.get('to') != i['status']:
                bad.append(f"{i['id']}: born {i['status']!r} with no run entry whose 'to' is {i['status']!r}")
            if not i.get('runs') and not any(i.get(k) for k in ('filed_at', 'generated_at', 'aged_from')):
                # backlog.py ages an item from these: without one it is 'undated' and its wait is invisible (K189-K191, P44, 2026-12-08)
                bad.append(f"{i['id']}: born with no run and no filed_at: set filed_at (ISO time) so backlog.py can age it")
            continue
        if i.get('baseline') != o.get('baseline'):
            bad.append(f"{i['id']}: baseline changed; baselines were set once (P37b) and are frozen")
        if o['status'] == i['status']:
            continue
        last = (i.get('runs') or [{}])[-1]
        oc = last.get('outcome')
        if len(i.get('runs') or []) <= len(o.get('runs') or []) or not oc:
            bad.append(f"{i['id']}: {o['status']} -> {i['status']} with no new run entry carrying an outcome")
            continue
        if (o['status'], oc) not in T.TABLE:
            bad.append(f"{i['id']}: {o['status']} -> {i['status']} on {oc!r}: not a move in transitions.py")
            continue
        allowed = {T.TABLE[(o['status'], oc)]} | ({'escalated'} if oc in ('failed', 'lease_expired', 'lost') else set())
        if i['status'] not in allowed:
            bad.append(f"{i['id']}: {o['status']} on {oc!r} gives {sorted(allowed)}, not {i['status']!r}")
    return bad


def code_check():
    """An open code item must pass worker/code_job.py's prepare gate, or the worker fails it twice for nothing (K88,
    runs 45832352658 and 45833902349: a new file in a folder that did not exist). The same rule, checked on origin/main's
    tree: files listed in touches, each one on main or in code.new (a new file: not on main, its folder on main, a plain
    source or text type), and a tests file that exists or is new."""
    import os, re, subprocess
    here = os.path.dirname(os.path.abspath(sys.argv[1]))
    t = subprocess.run(['git', '-C', here, 'ls-tree', '-r', '--full-tree', '--name-only', 'origin/main'], capture_output=True, text=True)
    if t.returncode:
        return ['note: origin/main not reachable; code-item check skipped']
    tree = set(t.stdout.split())
    dirs = {os.path.dirname(f) for f in tree} | {''}
    dirs |= {d.rsplit('/', k)[0] for d in list(dirs) for k in range(1, d.count('/') + 1)}
    test_re, ext = re.compile(r"^[\w./-]+/test_[\w-]+\.py$"), ('.py', '.md', '.json', '.c', '.h', '.txt')
    new_ok = lambda p: p not in tree and os.path.dirname(p) in dirs and p.endswith(ext)
    bad = []
    for i in items:
        c = i.get('code')
        if not c or i.get('status') not in ('open', 'proposed'):
            continue
        files, test, new = c.get('files') or [], c.get('test', ''), set(c.get('new') or [])
        wrong = [p for p in files if p not in i.get('touches', []) or not (p in tree or (p in new and new_ok(p)))]
        if wrong or not files or not test_re.fullmatch(test or '') or not (test in tree or (test in new and new_ok(test))):
            bad.append(f"{i['id']}: code item the worker's prepare step would refuse (files {wrong or files}, test {test!r}): "
                       "each file in touches and on main, or in code.new with its folder already on main")
    return bad
for m in code_check():
    (print(m, file=sys.stderr) if m.startswith('note:') else errs.append(m))
for m in transition_check():
    (print(m, file=sys.stderr) if m.startswith('note:') else errs.append(m))
for i in items:
    if 'origin' in i and i['origin'] not in ('follow-up', 'new', 'generated', 'review'):   # generated: worker/generate.py (P27), born 'proposed'; review: worker/intake_review.py, an outside review's open findings   # follow-up: from finishing or checking work; new: a new direction
        errs.append(f"{i.get('id')}: origin must be follow-up or new")
    for f, allowed in (('kind', KIND), ('status', STATUS), ('needs', NEEDS), ('value', set(VALUE)), ('severity', SEV)):
        if i.get(f) not in allowed:
            errs.append(f"{i['id']}: bad {f} {i.get(f)!r}")
    if not i.get('next'):
        errs.append(f"{i['id']}: no next step")
    if not i.get('refs'):
        errs.append(f"{i['id']}: no refs")
    if 'priority' in i and not isinstance(i['priority'], int):
        errs.append(f"{i['id']}: priority must be an integer (lower first)")
    if not isinstance(i.get('cost'), (int, float)):
        errs.append(f"{i['id']}: cost must be a number (paid estimate, 0 if free)")
    for b in i.get('blocked_by', []):
        if b not in by:
            errs.append(f"{i['id']}: unknown blocker {b}")
    for b in i.get('informs', []):   # queue P21: feeds another item's decisions without making it wait
        if b not in by or b == i['id']:
            errs.append(f"{i['id']}: informs unknown or self item {b}")


def cyc(n, seen):
    if n in seen:
        return True
    return any(cyc(b, seen | {n}) for b in by.get(n, {}).get('blocked_by', []) if b in by)


for i in items:
    if cyc(i['id'], set()):
        errs.append(f"{i['id']}: blocker cycle")
LIVE = ('open', 'in progress', 'blocked', 'review', 'escalated', 'waiting on the owner', 'scheduled')
for i in items:
    if i['status'] in LIVE and not i.get('touches'):
        errs.append(f"{i['id']}: open items must say what they touch (files, paths, branches): add 'touches'")
bids = [b['id'] for b in q.get('batches', [])]
for b in q.get('batches', []):
    for x in b['items']:
        if x not in by:
            errs.append(f"batch {b['id']}: unknown item {x}")
        elif by[x].get('batch') != b['id']:
            errs.append(f"{x}: listed in batch {b['id']} but its batch field says {by[x].get('batch')!r}")
for i in items:
    if i.get('batch') and i['batch'] not in bids:
        errs.append(f"{i['id']}: unknown batch {i['batch']}")
if errs:
    print('\n'.join(errs), file=sys.stderr)
    sys.exit(1)


def open_blockers(i):
    return [b for b in i.get('blocked_by', []) if by[b]['status'] != 'done']


def unlocks(i, memo={}):
    """Open items that wait on i, directly or through other items: the critical path goes first."""
    if i['id'] not in memo:
        memo[i['id']] = {j['id'] for j in items if j['status'] != 'done' and i['id'] in j.get('blocked_by', [])}
        for d in list(memo[i['id']]):
            memo[i['id']] |= unlocks(by[d])
    return memo[i['id']]


def job_type(i):
    """The kinds of item a worker can claim: the same rule as worker/queue_ops.py job_type on main (S1-F003/F004,
    2026-12-12). This page said 'Can run now (75)' while queue_ops.ready() could claim 0 of 95 open items; an item with
    no executor now has its own group instead of hiding in that count. Must match queue_ops.job_type; the cross-stage
    rule check (S1 program item 1, audit/notes/2026-12-12/system-findings.md) is to compare them."""
    return 'doc' if i.get('targets') else 'research' if i.get('research') else 'code' if i.get('code') else None


groups = [('Can run now', lambda i: i['status'] in ('open', 'in progress') and not open_blockers(i) and i['needs'] != 'the owner' and job_type(i)),
          ('Open with no executor yet (its work type has no job a worker can run; see worker/classify.py)', lambda i: i['status'] in ('open', 'in progress') and not open_blockers(i) and i['needs'] != 'the owner' and not job_type(i)),
          ('Waiting on a blocker', lambda i: i['status'] in ('open', 'in progress', 'blocked') and open_blockers(i)),
          ('Review by the next tier (a worker result to confirm: no change, or a PR)', lambda i: i['status'] == 'review' and i['needs'] != 'the owner'),
          ('Escalated (a check failed; the next tier takes it)', lambda i: i['status'] == 'escalated' and i['needs'] != 'the owner'),
          ('Needs the owner', lambda i: i['status'] == 'waiting on the owner' or (i['needs'] == 'the owner' and i['status'] not in ('done', 'parked', 'scheduled'))),
          ('Proposed by the generator (a gate with known-answer controls decides; P27)', lambda i: i['status'] == 'proposed'),
          ('Scheduled', lambda i: i['status'] == 'scheduled'),
          ('Parked', lambda i: i['status'] == 'parked'),
          ('Done', lambda i: i['status'] == 'done')]
def key(t):
    return t.split(' (')[0].strip().rstrip('/')


def overlap(a, b):
    """Shared touch points: the same path, or one path inside the other."""
    hits = set()
    for x in a.get('touches', []):
        for y in b.get('touches', []):
            kx, ky = key(x), key(y)
            if kx == ky or kx.startswith(ky + '/') or ky.startswith(kx + '/'):
                hits.add(kx if len(kx) >= len(ky) else ky)
    return hits


live = [i for i in items if i['status'] in LIVE]
shared = []
for n, a in enumerate(live):
    for b in live[n + 1:]:
        h = overlap(a, b)
        ordered = b['id'] in unlocks(a) or a['id'] in unlocks(b)  # a dependency already sequences them
        if h and not ordered and (a.get('batch') != b.get('batch') or not a.get('batch')):
            shared.append((a['id'], a.get('batch', '-'), b['id'], b.get('batch', '-'), sorted(h)))
for s_ in shared:
    print(f"note: {s_[0]} ({s_[1]}) and {s_[2]} ({s_[3]}) both touch {', '.join(s_[4])}", file=sys.stderr)

placed = set()
out = [f"# {q['title']}", '', q.get('intro', ''), '']
if shared:
    out += ['## Shared work across batches, not yet ordered (do together, or add a blocker)', '', '| item | batch | item | batch | both touch |', '|---|---|---|---|---|']
    out += [f"| {a} | {ba} | {b} | {bb} | {', '.join(h)} |" for a, ba, b, bb, h in shared]
    out.append('')
if q.get('batches'):
    def bkey(b):
        live = [by[x] for x in b['items'] if by[x]['status'] not in ('done', 'parked')]
        ready = any(not open_blockers(i) for i in live)
        reach = set().union(*[unlocks(i) for i in live]) - set(b['items']) if live else set()
        return (not ready, -len(reach), b['id'])
    out += ['## Batches (related items done together)', '', '| batch | items (open) | ready now | unlocks outside it | why together | worker |', '|---|---|---|---|---|---|']
    for b in sorted(q['batches'], key=bkey):
        live = [x for x in b['items'] if by[x]['status'] not in ('done', 'parked')]
        ready = [x for x in live if not open_blockers(by[x])]
        reach = set().union(*[unlocks(by[x]) for x in live]) - set(b['items']) if live else set()
        out.append(f"| {b['id']} {b['name']} | {', '.join(live) or 'all done'} | {', '.join(ready) or '-'} | {len(reach) or ''} | {b['why']} | {b['worker']} |")
    out.append('')
for name, pred in groups:
    rows = [i for i in items if i['id'] not in placed and pred(i)]
    rows.sort(key=lambda i: (i.get('priority', 99), -len(unlocks(i)), VALUE[i['value']], i['cost'], i['id']))
    if not rows:
        if name == 'Can run now':   # always shown, 0 too: the dashboard and the Exagium connector read this count
            out += [f'## {name} (0)', '', 'No open item has a job a worker can claim.', '']
        continue
    out += [f'## {name} ({len(rows)})', '', '| id | batch | unlocks | severity | value | kind | title | next | refs |', '|---|---|---|---|---|---|---|---|---|']
    for i in rows:
        placed.add(i['id'])
        nxt = i['next'] + (f" (blocked by {', '.join(open_blockers(i))})" if open_blockers(i) else '')
        out.append(f"| {i['id']} | {i.get('batch', '')} | {len(unlocks(i)) or ''} | {i['severity']} | {i['value']} | {i['kind']} | {i['title']} | {nxt} | {'; '.join(i['refs'])} |")
    out.append('')
left = [i['id'] for i in items if i['id'] not in placed]
if left:
    print('items fell through every group: ' + ', '.join(left), file=sys.stderr)
    sys.exit(1)
print('\n'.join(out))
