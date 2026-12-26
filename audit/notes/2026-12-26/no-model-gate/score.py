import sys; sys.path.insert(0,'/home/claude/forge/risk'); from gate import *
def verdict(T):
    n,u,b=T['items'],T['useful'],T['blocked']; ub=len(T['useful_blocked']); sv=T['attempts_saved']/T['attempts']; fu=ub/u if u else 0; fo=(b-ub)/(n-u)
    v='too_few' if u<15 else 'does_not_help' if sv<.2 else 'adopt' if fu<=.05 and fu<=fo/2 else 'too_blunt'
    return dict(verdict=v,saved=round(sv,3),useful_blocked=round(fu,3),others_blocked=round(fo,3))
if __name__=='__main__':
    X=[i for i in C if not dev(i) and day(i)<SETTLED]; T=table(X); print(json.dumps(T)); print(verdict(T))
    N=[i for i in C if not dev(i) and day(i)>=SETTLED]; T=table(N); print('new, apart:',json.dumps(T)); 
    print('\n-- after the verdict, exploratory, both halves')
    Y=[i for i in C if day(i)<SETTLED]; L={i['id']:useful(i['id']) for i in Y}
    print('attempts',sum(map(attempts,Y)),'on items the worker landed',sum(attempts(i) for i in Y if i['id'] in land),'| on useful items',sum(attempts(i) for i in Y if L[i['id']]))
    k=collections.Counter()
    for i in Y:
        for r in i.get('runs',[]):
            if 'edits' in r or r.get('run'): k[(r.get('outcome'),re.sub(r'\W+',' ',str(r.get('where') or ''))[:40])]+=1
    print(k.most_common(14)); w=collections.Counter()
    for i in Y:
        for r in i.get('runs',[]):
            if ('edits' in r or r.get('run')) and r.get('outcome')=='failed': w[re.sub(r'[\w./]*\d[\w./]*','#',str(r.get('why') or r.get('result')))[:80]]+=1
    print(w.most_common(14))
    ones=collections.Counter(min(attempts(i),6) for i in Y); print('attempts per item',sorted(ones.items())); print('share of attempts beyond the 2nd',round(sum(max(0,attempts(i)-2) for i in Y)/sum(map(attempts,Y)),3))
    q=[i for i in C if not dev(i) and day(i)<SETTLED and not gate(i) and query(i)]; q.sort(key=lambda i:hashlib.sha256(('q'+i['id']).encode()).hexdigest()); print('query sample',[i['id'] for i in q[:8]])
    s=sorted([i for i in C if not dev(i) and day(i)<SETTLED and i['id'] in land],key=lambda i:hashlib.sha256(('u'+i['id']).encode()).hexdigest())[:10]; print('label sample',[(i['id'],own(i['id'])) for i in s])
