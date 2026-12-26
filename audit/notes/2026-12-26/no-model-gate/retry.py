import sys; sys.path.insert(0,'/home/claude/forge/risk'); import relabel; from relabel import *
X=[i for i in C if day(i)<SETTLED]; W=[i for i in X if i['id'] in land]; U={i['id'] for i in W if own2(i['id'])}
def nth(i):
    """number of the attempt whose PR landed: the last 'pr' attempt recorded before the first landing"""
    t0=min(subprocess.run(['date','-u','-d',t,'+%FT%TZ'],capture_output=True,text=True).stdout.strip() for _,t,_ in land[i['id']]); a=[r for r in i.get('runs',[]) if ('edits' in r or r.get('run')) and (r.get('at') or '')<=t0]
    return len(a)
c=collections.Counter((min(nth(i),5),i['id'] in U) for i in W); tot=collections.Counter()
for i in X:
    for n in range(1,attempts(i)+1): tot[min(n,5)]+=1
for n in range(0,6): print('attempt',n,'made',tot[n],'landed',c[n,True]+c[n,False],'of them used',c[n,True])
