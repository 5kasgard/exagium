"""Correction after the review: the same checks and rule, with four faults in the label 'useful' mended for every item alike."""
import sys,bisect; sys.path.insert(0,'/home/claude/forge/risk'); import gate as G; from gate import *; from score import verdict
def strip(n):
    for x in ast.walk(n):
        if isinstance(x,(ast.FunctionDef,ast.ClassDef,ast.AsyncFunctionDef,ast.Module)) and x.body and isinstance(x.body[0],ast.Expr) and isinstance(getattr(x.body[0],'value',None),ast.Constant) and isinstance(x.body[0].value.value,str): x.body=x.body[1:] or [ast.Pass()]
    return n
def parts(s):
    try: t=strip(ast.parse(s))
    except SyntaxError: return None
    return {getattr(n,'name',None) or f'top{ast.dump(n)[:60]}':ast.dump(n) for n in t.body}
T={p:ast.parse(s) for p,s in SRC.items() if p.endswith('.py') and (lambda: True)() and parts(s) is not None}
def imported(f,n):
    stem=os.path.basename(f)[:-3]; own_=T.get(f)
    if own_ and any(isinstance(x,ast.Name) and x.id==n and isinstance(x.ctx,ast.Load) for x in ast.walk(own_)): return True
    for p,t in T.items():
        if p==f: continue
        al=set()
        for x in ast.walk(t):
            if isinstance(x,ast.ImportFrom):
                for a in x.names:
                    if a.name==n and (x.module or '').split('.')[-1]==stem: return True
                    if a.name==stem: al.add(a.asname or a.name)
            elif isinstance(x,ast.Import):
                for a in x.names:
                    if a.name.split('.')[-1]==stem: al.add(a.asname or a.name)
        if al and any(isinstance(x,ast.Attribute) and x.attr==n and ast.unparse(x.value) in al for x in ast.walk(t)): return True
    return any(re.search(rf'\b{stem}\b[^\n]*\b{n}\b',s) for p,s in SRC.items() if p.endswith('.yml'))
clock=sorted({(int(m),r['at']) for i in I for r in i.get('runs',[]) for m in re.findall(r'worker-(\d{11})',str(r.get('worker'))) if r.get('at')})
def when(run): k=bisect.bisect(clock,(run,'z')); return clock[min(k,len(clock)-1)][1]
VR=collections.defaultdict(list)
import glob
for f in glob.glob('/tmp/rr/experiments/*/*/verdict.json'):
    d=json.load(open(f))
    while isinstance(d,dict): d=d.get('verdict')
    if d in('holds','fails'): VR[f.split('/')[-3]].append(when(int(re.sub(r'\D','',f.split('/')[-2])[:11] or 0)))
def own2(iid):
    i=QBY[iid]; ex=[os.path.basename(p)[:-3] for p in (i.get('code') or {}).get('files',[]) if p.startswith('experiments/') and nontest(p)]; L=land.get(iid,[])
    said=i['next']+' '.join(str(r.get('result')) for r in i.get('runs',[]))
    if not L:
        if re.search('supersed',said) or not re.search(r'DONE —|merged to main as|landed as',said): return False
        return any(VR.get(e) for e in ex) if ex else True
    t0=min(t for _,t,_ in L); t0=subprocess.run(['date','-u','-d',t0,'+%FT%TZ'],capture_output=True,text=True).stdout.strip()
    if ex: return any(t>=t0 for e in ex for t in VR.get(e,[]))
    for h,_,_ in L:
        fs=[p for p in g('show','--format=','--name-only',h).split() if nontest(p)]
        if any(not p.endswith('.py') for p in g('show','--format=','--name-only',h).split() if not p.endswith('.md')): return True
        for p in fs:
            a,b=parts(g('show',f'{h}~1:{p}') or ''),parts(g('show',f'{h}:{p}'))
            if a is None or b is None: continue
            if any(k in b and b[k]!=a[k] or k not in b for k in a): return True
            new=[k for k in b if k not in a and re.fullmatch(r'\w+',k) and not k.startswith('top')]
            if any(n in ('generate','main','predict') and p.startswith('tasks/') or imported(p,n) for n in new if not n.startswith('_')): return True
    return False
G.own=own2
if __name__=='__main__':
    for nm,X in (('test',[i for i in C if not dev(i) and day(i)<SETTLED]),('development',[i for i in C if dev(i) and day(i)<SETTLED])):
        R=table(X); print(nm,{k:v for k,v in R.items() if 'known' not in k}); print('   ',verdict(R))
    print('review labels',[(k,own2(k)) for k in 'K171 K280 K216 K210 G11 K185 K178 K158 K102 G17'.split()])
    X=[i for i in C if day(i)<SETTLED]; print('landed by worker',sum(i['id'] in land for i in X),'of',len(X),'| own work used',sum(own2(i['id']) and i['id'] in land for i in X),'| attempts',sum(map(attempts,X)))
    k=collections.Counter()
    for i in X:
        for r in i.get('runs',[]):
            if 'edits' in r or r.get('run'):
                w=str(r.get('why')); k['pr' if r.get('outcome')=='pr' else 'reviewer refused' if 'reviewer:' in w else 'no edits' if 'no edits' in w else 'no coder reply' if 'no usable reply' in w else 'tests failed' if re.search(r'rc \d',w) else 'other']+=1
    print('settled attempts end as',k.most_common())
