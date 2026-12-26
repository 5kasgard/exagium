import json,re,collections,subprocess,hashlib
I=json.load(open('/tmp/q.json'))['items']; C=[i for i in I if i.get('code')]
H='/home/claude/forge/hist'
g=lambda *a: subprocess.run(['git','-C',H,*a],capture_output=True,text=True).stdout
dev=lambda i: int(hashlib.sha256(i['id'].encode()).hexdigest(),16)%2==0
land=collections.defaultdict(list)
for e in g('log','--format=%h|%cI|%s').splitlines():
    h,t,s=e.split('|',2); m=re.match(r'worker: ([A-Z]\w*(?:-\w+)*) \(code\)',s)
    if m: land[m.group(1)].append((h,t,s))
claims=lambda i: sum(r.get('outcome')=='claim' for r in i.get('runs',[]))
text=lambda i: re.split(r'PREVIOUS ATTEMPT',i['next'])[0]
import ast,os,functools
nontest=lambda p: p.endswith('.py') and not os.path.basename(p).startswith('test')
attempts=lambda i: sum('edits' in r or bool(r.get('run')) for r in i.get('runs',[]))
@functools.lru_cache(None)
def uses():
    u=collections.Counter()
    for p in g('ls-files','*.py').split():
        if not nontest(p) or p.startswith(('runs/','record/')): continue
        try: t=ast.parse(open(f'{H}/{p}').read())
        except Exception: continue
        for n in ast.walk(t):
            if isinstance(n,ast.Name): u[n.id]+=1
            elif isinstance(n,ast.Attribute): u[n.attr]+=1
            elif isinstance(n,ast.ImportFrom):
                for a in n.names: u[a.name]+=1
            elif isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value.isidentifier(): u[n.value]+=1
    for p in g('ls-files','.github/workflows/*.yml').split():
        for w in set(re.findall(r'\w+',open(f'{H}/{p}').read())): u[w]+=1
    return u
def own_use(iid):
    """how a landed item's change is used today; None if the worker landed nothing"""
    out=[]
    for h,_,_ in land.get(iid,[]):
        f=None; added=[]; changed=False
        for l in g('show','--format=','--unified=0',h).splitlines():
            if l.startswith('+++ '): f=l[6:]
            elif f and nontest(f):
                m=re.match(r'\+(?:def|class) (\w+)',l) or re.match(r'\+([A-Z_]{3,}) *=',l)
                if m: added.append((f,m.group(1)))
                if l.startswith('-') and not l.startswith('---') and l[1:].strip() and not l[1:].strip().startswith('#'): changed=True
        out.append((added,changed))
    return out or None
