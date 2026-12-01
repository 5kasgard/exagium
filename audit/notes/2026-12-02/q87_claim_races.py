import json,subprocess,io,zipfile,collections,concurrent.futures as cf,os
R='repos/5kasgard/exagium'
arts=[]
for page in range(1,8):
    d=json.loads(subprocess.check_output(['gh','api',f'{R}/actions/artifacts?per_page=100&name=claim&page={page}']))
    arts+=d['artifacts']
    if len(d['artifacts'])<100: break
def get(a):
    p=f"churn/{a['id']}.json"
    if os.path.exists(p): return a,json.load(open(p))
    try:
        b=subprocess.check_output(['gh','api',f"{R}/actions/artifacts/{a['id']}/zip"],stderr=subprocess.DEVNULL)
        z=zipfile.ZipFile(io.BytesIO(b)); c=json.loads(z.read([n for n in z.namelist() if n.endswith('claim.json')][0]))
    except Exception as e: c={'_err':str(e)[:80]}
    json.dump(c,open(p,'w')); return a,c
rows=[]
with cf.ThreadPoolExecutor(8) as ex:
    for a,c in ex.map(get,arts): rows.append((a['created_at'],a['workflow_run']['id'] if a.get('workflow_run') else None,c))
json.dump([(t,r,{k:c.get(k) for k in ('attempts','lost_races','_err')}|{'item':(c.get('item') or {}).get('id') if isinstance(c.get('item'),dict) else None}) for t,r,c in rows],open('churn_rows.json','w'))
print('artifacts',len(arts),'oldest',min(r[0] for r in rows),'newest',max(r[0] for r in rows))
