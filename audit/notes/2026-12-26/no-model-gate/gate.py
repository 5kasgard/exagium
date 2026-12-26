"""Does a coding job need a model? Three checks without one, applied to past jobs. See PLAN.md."""
import sys; sys.path.insert(0,'/home/claude/forge/risk')
from gate_common import *
V=json.load(open('/home/claude/forge/risk/verdicts.json')); QBY={i['id']:i for i in I}
KIDS=collections.defaultdict(set); DEPS=collections.defaultdict(set)
for i in I:
    for p in ([i.get('split_from')] if isinstance(i.get('split_from'),str) else i.get('split_from') or [])+[i.get('parent')]:
        if p: KIDS[p].add(i['id'])
    for b in i.get('blocked_by') or []: DEPS[b].add(i['id'])
SRC={p:open(f'{H}/{p}').read() for p in g('ls-files').split() if p.endswith(('.py','.yml')) and nontest(p.replace('.yml','.py')) and not p.startswith(('runs/','record/'))}
NAMES={}
for p,s in SRC.items():
    if p.endswith('.py'):
        c=collections.Counter()
        try:
            for n in ast.walk(ast.parse(s)):
                if isinstance(n,ast.Name): c[n.id]+=1
                elif isinstance(n,ast.Attribute): c[n.attr]+=1
                elif isinstance(n,ast.ImportFrom):
                    for a in n.names: c[a.name]+=1
                elif isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value.isidentifier(): c[n.value]+=1
        except SyntaxError: pass
        NAMES[p]=c
CONTRACT={'generate','main','predict','run','rule','PLAN'}
def used(f,n):
    if n in CONTRACT: return True
    if NAMES.get(f,{}).get(n): return True
    stem=os.path.basename(f)[:-3]
    return any(c.get(n) and c.get(stem) for p,c in NAMES.items() if p!=f) or any(re.search(rf'\b{n}\b',s) for p,s in SRC.items() if p.endswith('.yml'))
def own(iid):
    i=QBY[iid]; o=own_use(iid)
    if not o: return bool(re.search(r'DONE —|merged to main as|landed as',i['next']+' '.join(str(r.get('result')) for r in i.get('runs',[]))))   # landed by someone else
    ex=[p for p in (i.get('code') or {}).get('files',[]) if p.startswith('experiments/') and nontest(p)]
    if ex: return any(set(V.get(os.path.basename(p)[:-3],{}))&{'holds','fails'} for p in ex)
    names=[x for a,_ in o for x in a]
    names=[x for x in names if not x[1].startswith('_') and not x[1].isupper()] or names   # a constant or private helper is used by its own function, which says nothing
    return any(c for _,c in o) or not names or any(used(f,n) for f,n in names)
def useful(iid,seen=()):
    return own(iid) or any(useful(k,(*seen,iid)) for k in KIDS[iid] if k not in seen and k in QBY)
# ---- the checks: only what stood in the item when it was filed, and the code of that day
def day(i): return i.get('filed_at') or i.get('generated_at') or (i.get('runs') or [{}])[0].get('at') or '2026-11-20'
@functools.lru_cache(None)
def tree(d): return g('rev-list','-1',f'--before={d}','HEAD').strip()
@functools.lru_cache(None)
def old(rev,p): return g('show',f'{rev}:{p}')
def defined(i):
    rev=tree(day(i)); d=set()
    for p in i['code']['files']:
        if nontest(p) and p not in (i['code'].get('new') or []): d|=set(re.findall(r'^\s*(?:async )?def (\w+)|^\s*class (\w+)|^([A-Z][A-Z_]{2,}) *=',old(rev,p),re.M)) and {x for t in re.findall(r'^\s*(?:async )?def (\w+)|^\s*class (\w+)|^([A-Z][A-Z_]{2,}) *=',old(rev,p),re.M) for x in t if x}
    return d
CHANGE=r'(?:chang\w*|fix\w*|make|replac\w*|extend\w*|updat\w*|modif\w*|mov\w*|remov\w*|refactor\w*|rename\w*|in|let|have|guard|wrap\w*|so that|and)\W+(?:the |existing |function |its |`)*'
CALLER=r'\b(?:call(?:s|ed)?|us(?:e|es|ed)|wire[sd]?|invoke[sd]?|import(?:s|ed)?|print(?:s|ed)?|report(?:s|ed)?|show[sn]?|add(?:s|ed)?|return(?:s|ed)?)\b[^.;]{0,60}\b(?:by|from|in|into|to)\b[^.;]{0,40}?\b(%s)\b'
def need(i):
    """why the item's result has a user, or None"""
    t=i['title']+'. '+text(i); fs=[p for p in i['code']['files'] if nontest(p)]; low=t.lower()
    if re.search(r'defect:|fix review finding|finding [zs]\d|bug|crash|wrong|fails on (?:today|the current)',low): return 'defect'
    if any(p.startswith('experiments/') for p in fs):
        if re.search(r'\brun\(\)',t) and re.search(r'\brule\b',t): return 'experiment'
    d=defined(i)-{'main'}
    hit=[n for n in d if re.search(CHANGE+re.escape(n)+r'\b',t,re.I) and not re.search(re.escape(n)+r'\W*(?:\([^)]*\))?\W*(?:is |are |stays? |keeps? )?(?:unchanged|as it is|as is)|(?:unchanged|not change|leave|like|existing)\W+(?:the )?'+re.escape(n),t,re.I)]
    if hit: return 'changes '+hit[0]
    if not fs: return 'tests or other files'
    if re.search(r'\bmain\(\)|command line|\bCLI\b|workflow|\.yml\b|run\(\) (?:calls|uses|returns|adds)',t): return 'entry point'
    others=[n for n in d if re.search(CALLER%re.escape(n),t)]
    if others: return 'called by '+others[0]
    if any(p.startswith('tasks/') for p in fs): return 'task by contract'
    if any(day(QBY[k])[:10]<=day(i)[:10] for k in DEPS[i['id']] if k in QBY): return 'an item waits for it'
    # only a job that adds something new can lack a user; a job that alters what is there has one already
    new=[n for n in re.findall(r'\b(?:add|create|write|with|and|,)\s+(?:a |an |one |two |three |new |pure |small |tiny |stdlib |python |function |def |helper |`)*(\w+)\(',t,re.I) if n not in d]
    if not new and not (i['code'].get('new') and re.search(r'\b(?:create|new)\b',low)) and not re.search(r'pure (?:function|helper)|helper',low): return 'alters what is there'
    return None
def words(s): return {w for w in re.findall(r'[a-z_]{4,}',s.lower())}-{'pure','function','helper','test','tests','with','that','from','experiment','step','split','failing','passing','keyed'}
ORDER=sorted(C,key=day)
def dup(i):
    w=words(i['title'])
    for j in ORDER:
        if j['id']==i['id'] or day(j)>=day(i): break
        if len(w)>=4 and set(j['code']['files'])&set(i['code']['files']) and len(w&words(j['title']))/len(w|words(j['title']))>=.7 and any(t<=day(i) for _,t,_ in land.get(j['id'],[])): return j['id']
def query(i):
    t=(i['title']+' '+text(i)).lower()
    return bool(re.search(r'queue\.json|ledger|calls\.jsonl|recorded|records|result(?:s)? files|draft\.json|run record|rows',t) and re.search(r'\bcount|\bper\b|share|group|join|\bsum|rate|median|average|fraction|how many',t) and not re.search(r'defect:|finding',t))
def known(i): return bool(re.search(r'\brename\b|add [\'"`]\w+[\'"`] to (?:the )?[A-Z_]{3,}|set [A-Z_]{3,} to|change [A-Z_]{3,} (?:from|to)|missing import|add (?:the )?import',i['title']+' '+text(i)))
def gate(i):
    if not need(i): return 'no user named'
    if dup(i): return 'landed before'
SETTLED='2026-12-19'
def table(X):
    L={i['id']:useful(i['id']) for i in X}; A=sum(map(attempts,X)); B=[i for i in X if gate(i)]
    u=[i for i in X if L[i['id']]]; return dict(items=len(X),attempts=A,useful=len(u),blocked=len(B),attempts_saved=sum(map(attempts,B)),useful_blocked=[i['id'] for i in B if L[i['id']]],query=sum(query(i) for i in X if not gate(i)),query_attempts=sum(attempts(i) for i in X if not gate(i) and query(i)),known=sum(known(i) for i in X if not gate(i)),known_attempts=sum(attempts(i) for i in X if not gate(i) and known(i)))
